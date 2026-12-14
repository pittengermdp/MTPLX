//! The macOS calls behind Overdrive's read-only hardware readers:
//! CoreFoundation, `IOKit` (the `IORegistry`, `AppleSMC`, `IOHIDEventSystem`
//! and the power-management preferences), `libIOReport`, `sysctlbyname`,
//! notify(3), `access(2)` and `dlsym`.
//!
//! This is the crate's only module with `unsafe` code, and nothing it exports
//! is `unsafe`: CoreFoundation objects are owned by [`CfRef`] and released on
//! drop, `IOKit` objects are released before a wrapper returns (or when the
//! [`SmcConnection`] drops), and raw pointers never leave the module.
//!
//! Every call here reads. The `AppleSMC` user client is sent only the three
//! read commands of [`SmcCommand`] (key info, key read, key by index), so a
//! key write cannot be expressed; `sysctlbyname` never gets a new value;
//! notify(3) is only registered and read; and the `IORegistry`, `IOReport`
//! and `IOHIDEventSystem` objects are only copied and sampled.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt as _;
use std::path::Path;
use std::ptr::{self, NonNull};

/// A CoreFoundation object reference (`CFTypeRef` and its kin).
type CfTypeRef = *const c_void;

/// `kCFStringEncodingUTF8`.
const UTF8: u32 = 0x0800_0100;

/// `kCFNumberSInt32Type`.
const CF_NUMBER_SINT32: isize = 3;

/// `kCFNumberSInt64Type`.
const CF_NUMBER_SINT64: isize = 4;

/// `RTLD_DEFAULT` on macOS: search every image the process loaded.
const RTLD_DEFAULT: *mut c_void = ptr::without_provenance_mut(usize::MAX - 1);

/// `X_OK` for `access(2)`.
const X_OK: c_int = 1;

/// An opaque CoreFoundation callbacks structure; only its address is used.
#[repr(C)]
struct CfDictionaryCallBacks {
    _opaque: [u8; 0],
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFTypeDictionaryKeyCallBacks: CfDictionaryCallBacks;
    static kCFTypeDictionaryValueCallBacks: CfDictionaryCallBacks;
    fn CFRelease(cf: CfTypeRef);
    fn CFGetTypeID(cf: CfTypeRef) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFStringCreateWithCString(alloc: CfTypeRef, text: *const c_char, encoding: u32)
    -> CfTypeRef;
    fn CFStringGetCString(text: CfTypeRef, buffer: *mut c_char, size: isize, encoding: u32) -> u8;
    fn CFDictionaryGetTypeID() -> usize;
    fn CFDictionaryGetValue(dict: CfTypeRef, key: CfTypeRef) -> CfTypeRef;
    fn CFDictionaryCreateMutable(
        alloc: CfTypeRef,
        capacity: isize,
        key_callbacks: *const CfDictionaryCallBacks,
        value_callbacks: *const CfDictionaryCallBacks,
    ) -> CfTypeRef;
    fn CFDictionarySetValue(dict: CfTypeRef, key: CfTypeRef, value: CfTypeRef);
    fn CFArrayGetCount(array: CfTypeRef) -> isize;
    fn CFArrayGetValueAtIndex(array: CfTypeRef, index: isize) -> CfTypeRef;
    fn CFDataGetTypeID() -> usize;
    fn CFDataGetLength(data: CfTypeRef) -> isize;
    fn CFDataGetBytePtr(data: CfTypeRef) -> *const u8;
    fn CFNumberGetTypeID() -> usize;
    fn CFNumberCreate(alloc: CfTypeRef, number_type: isize, value: *const c_void) -> CfTypeRef;
    fn CFNumberGetValue(number: CfTypeRef, number_type: isize, value: *mut c_void) -> u8;
}

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> CfTypeRef;
    fn IOServiceGetMatchingServices(main_port: u32, matching: CfTypeRef, iterator: *mut u32)
    -> i32;
    fn IOServiceGetMatchingService(main_port: u32, matching: CfTypeRef) -> u32;
    fn IOIteratorNext(iterator: u32) -> u32;
    fn IORegistryEntryGetName(entry: u32, name: *mut c_char) -> i32;
    fn IORegistryEntryCreateCFProperty(
        entry: u32,
        key: CfTypeRef,
        alloc: CfTypeRef,
        options: u32,
    ) -> CfTypeRef;
    fn IOObjectRelease(object: u32) -> i32;
    fn IOServiceOpen(service: u32, owning_task: u32, kind: u32, connect: *mut u32) -> i32;
    fn IOServiceClose(connect: u32) -> i32;
    fn IOConnectCallStructMethod(
        connection: u32,
        selector: u32,
        input: *const c_void,
        input_size: usize,
        output: *mut c_void,
        output_size: *mut usize,
    ) -> i32;
    fn IOHIDEventSystemClientCreate(alloc: CfTypeRef) -> CfTypeRef;
    fn IOHIDEventSystemClientSetMatching(client: CfTypeRef, matching: CfTypeRef);
    fn IOHIDEventSystemClientCopyServices(client: CfTypeRef) -> CfTypeRef;
    fn IOHIDServiceClientCopyProperty(service: CfTypeRef, key: CfTypeRef) -> CfTypeRef;
    fn IOHIDServiceClientCopyEvent(
        service: CfTypeRef,
        event_type: i64,
        options: i32,
        timestamp: i64,
    ) -> CfTypeRef;
    fn IOHIDEventGetFloatValue(event: CfTypeRef, field: i32) -> f64;
}

#[link(name = "IOReport", kind = "dylib")]
unsafe extern "C" {
    fn IOReportCopyChannelsInGroup(
        group: CfTypeRef,
        subgroup: CfTypeRef,
        a: u64,
        b: u64,
        c: u64,
    ) -> CfTypeRef;
    fn IOReportCreateSubscription(
        a: CfTypeRef,
        desired: CfTypeRef,
        subscribed: *mut CfTypeRef,
        channel_id: u64,
        b: CfTypeRef,
    ) -> CfTypeRef;
    fn IOReportCreateSamples(
        subscription: CfTypeRef,
        channels: CfTypeRef,
        a: CfTypeRef,
    ) -> CfTypeRef;
    fn IOReportCreateSamplesDelta(
        previous: CfTypeRef,
        current: CfTypeRef,
        a: CfTypeRef,
    ) -> CfTypeRef;
    fn IOReportChannelGetChannelName(channel: CfTypeRef) -> CfTypeRef;
    fn IOReportChannelGetUnitLabel(channel: CfTypeRef) -> CfTypeRef;
    fn IOReportSimpleGetIntegerValue(channel: CfTypeRef, index: i32) -> i64;
    fn IOReportStateGetCount(channel: CfTypeRef) -> i32;
    fn IOReportStateGetNameForIndex(channel: CfTypeRef, index: i32) -> CfTypeRef;
    fn IOReportStateGetResidency(channel: CfTypeRef, index: i32) -> i64;
}

#[link(name = "System", kind = "dylib")]
unsafe extern "C" {
    static kOSThermalNotificationPressureLevelName: *const c_char;
    fn sysctlbyname(
        name: *const c_char,
        oldp: *mut c_void,
        oldlenp: *mut usize,
        newp: *mut c_void,
        newlen: usize,
    ) -> c_int;
    fn mach_task_self() -> u32;
    fn notify_register_check(name: *const c_char, token: *mut c_int) -> u32;
    fn notify_get_state(token: c_int, state: *mut u64) -> u32;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn access(path: *const c_char, mode: c_int) -> c_int;
}

/// An owned, non-null CoreFoundation object, released with `CFRelease` when
/// it drops.
pub(crate) struct CfRef(NonNull<c_void>);

// SAFETY: CoreFoundation's retain and release are thread-safe, and every
// `CfRef` the crate keeps between calls sits behind a `Mutex`, so the object
// is never used from two threads at once.
unsafe impl Send for CfRef {}

impl CfRef {
    /// Take ownership of a +1 reference from a CoreFoundation "Create" or
    /// "Copy" call; `None` for null.
    ///
    /// # Safety
    ///
    /// `raw` is null or a CoreFoundation object the caller owns one
    /// reference to and gives up.
    unsafe fn from_create(raw: CfTypeRef) -> Option<Self> {
        NonNull::new(raw.cast_mut()).map(Self)
    }

    fn as_ptr(&self) -> CfTypeRef {
        self.0.as_ptr().cast_const()
    }

    /// The object's CoreFoundation type id.
    fn type_id(&self) -> usize {
        // SAFETY: `self` is a live CoreFoundation object.
        unsafe { CFGetTypeID(self.as_ptr()) }
    }
}

impl Drop for CfRef {
    fn drop(&mut self) {
        // SAFETY: `self` owns exactly one reference, given up here once.
        unsafe { CFRelease(self.as_ptr()) }
    }
}

/// A UTF-8 `CFString` holding `text`: Python's `_cf_str`. `None` when `text`
/// holds a NUL or CoreFoundation fails.
pub(crate) fn cf_string(text: &str) -> Option<CfRef> {
    let text = CString::new(text).ok()?;
    // SAFETY: `text` is a valid NUL-terminated string for the whole call, and
    // a "Create" call returns a +1 reference (or null).
    unsafe { CfRef::from_create(CFStringCreateWithCString(ptr::null(), text.as_ptr(), UTF8)) }
}

/// Python's `_py_str`: the string `CFStringGetCString` writes into a
/// `capacity`-byte buffer, up to its first NUL and decoded lossily; `""` for
/// null, for an object that is no `CFString` and when the call fails.
///
/// # Safety
///
/// `raw` is null or a live CoreFoundation object for the whole call.
unsafe fn cf_string_value(raw: CfTypeRef, capacity: usize) -> String {
    // SAFETY: the caller's guarantee about `raw` carries over.
    unsafe { cf_string_bytes(raw, capacity) }.map_or_else(String::new, |bytes| {
        String::from_utf8_lossy(&bytes).into_owned()
    })
}

/// The bytes `CFStringGetCString` writes into a `capacity`-byte buffer, up
/// to the first NUL; `None` for null, a non-string and a failed call.
///
/// # Safety
///
/// `raw` is null or a live CoreFoundation object for the whole call.
unsafe fn cf_string_bytes(raw: CfTypeRef, capacity: usize) -> Option<Vec<u8>> {
    if raw.is_null() {
        return None;
    }
    // SAFETY: the caller guarantees `raw` is a live CoreFoundation object.
    if unsafe { CFGetTypeID(raw) != CFStringGetTypeID() } {
        return None;
    }
    let mut buffer: Vec<c_char> = vec![0; capacity];
    let size = isize::try_from(capacity).ok()?;
    // SAFETY: `raw` is a live CFString and `buffer` holds `size` writable
    // bytes; CoreFoundation writes at most that many, NUL included.
    let ok = unsafe { CFStringGetCString(raw, buffer.as_mut_ptr(), size, UTF8) };
    if ok == 0 {
        return None;
    }
    let end = buffer
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(capacity);
    Some(
        buffer[..end]
            .iter()
            .map(|&byte| byte.cast_unsigned())
            .collect(),
    )
}

/// The function `dlsym` finds for `name` in the loaded images, or null:
/// Python's `getattr(lib, name, None)`.
fn lookup_symbol(name: &CStr) -> *mut c_void {
    // SAFETY: `name` is NUL-terminated; `RTLD_DEFAULT` searches the images
    // already loaded, and IOKit is linked into this binary.
    unsafe { dlsym(RTLD_DEFAULT, name.as_ptr()) }
}

/// What [`IoReportSubscription::channels`] reads from one channel, chosen by
/// the caller from its name and the channel count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChannelRead {
    /// Leave the channel out.
    Skip,
    /// Read its unit label and `IOReportSimpleGetIntegerValue(ch, 0)`.
    Simple,
    /// Read its states and their residencies.
    States,
}

/// One `IOReport` channel of a delta sample, read as [`ChannelRead`] asked.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ReportChannel {
    /// `IOReportChannelGetChannelName`.
    pub(crate) name: String,
    /// `IOReportChannelGetUnitLabel` (simple reads only).
    pub(crate) unit: String,
    /// `IOReportSimpleGetIntegerValue(ch, 0)` (simple reads only).
    pub(crate) value: i64,
    /// `(IOReportStateGetNameForIndex, IOReportStateGetResidency)` for each
    /// state (state reads only; empty when the count is 0 or less).
    pub(crate) states: Vec<(String, i64)>,
}

/// A live `libIOReport` subscription: the subscription, its subscribed
/// channels and the `"IOReportChannels"` key a sample is read through.
pub(crate) struct IoReportSubscription {
    subscription: CfRef,
    channels: CfRef,
    channels_key: CfRef,
}

impl IoReportSubscription {
    /// Subscribe to `group`'s channels and take the first sample. The
    /// channels are copied with a null subgroup; when that copy is null and
    /// `subgroup` is given, it is retried with the subgroup (the GPU
    /// sampler's rule). `None` when any step fails; everything created so
    /// far is released.
    pub(crate) fn new(group: &str, subgroup: Option<&str>) -> Option<(Self, CfRef)> {
        let group_ref = cf_string(group);
        let subgroup_ref = subgroup.and_then(cf_string);
        let group_ref = group_ref?;
        // SAFETY: `group_ref` is a live CFString; a null subgroup asks for the
        // whole group; a "Copy" call returns a +1 reference (or null).
        let mut copied = unsafe {
            CfRef::from_create(IOReportCopyChannelsInGroup(
                group_ref.as_ptr(),
                ptr::null(),
                0,
                0,
                0,
            ))
        };
        if copied.is_none()
            && let Some(subgroup_ref) = &subgroup_ref
        {
            // SAFETY: as above, with a live subgroup CFString.
            copied = unsafe {
                CfRef::from_create(IOReportCopyChannelsInGroup(
                    group_ref.as_ptr(),
                    subgroup_ref.as_ptr(),
                    0,
                    0,
                    0,
                ))
            };
        }
        let copied = copied?;
        let mut subscribed: CfTypeRef = ptr::null();
        // SAFETY: `copied` is a live channel dictionary and `subscribed` a
        // valid out-pointer; both results are +1 references (or null).
        let (subscription, subscribed) = unsafe {
            let subscription = IOReportCreateSubscription(
                ptr::null(),
                copied.as_ptr(),
                &raw mut subscribed,
                0,
                ptr::null(),
            );
            (
                CfRef::from_create(subscription),
                CfRef::from_create(subscribed),
            )
        };
        let (Some(subscription), Some(channels)) = (subscription, subscribed) else {
            return None;
        };
        let channels_key = cf_string("IOReportChannels")?;
        let this = Self {
            subscription,
            channels,
            channels_key,
        };
        let first = this.sample()?;
        Some((this, first))
    }

    /// `IOReportCreateSamples` over the subscribed channels.
    pub(crate) fn sample(&self) -> Option<CfRef> {
        // SAFETY: the subscription and its channels are live; a "Create" call
        // returns a +1 reference (or null).
        unsafe {
            CfRef::from_create(IOReportCreateSamples(
                self.subscription.as_ptr(),
                self.channels.as_ptr(),
                ptr::null(),
            ))
        }
    }

    /// The channels of a delta sample, in order, read as `select(name,
    /// count)` asks (`count` is the number of channels in the sample); the
    /// first value is that count. An empty sample gives `(0, [])`.
    pub(crate) fn channels(
        &self,
        delta: &CfRef,
        select: impl Fn(&str, usize) -> ChannelRead,
    ) -> (usize, Vec<ReportChannel>) {
        // SAFETY: `delta` is a live sample dictionary and the key a live
        // CFString; the array it returns is borrowed from `delta`.
        let array = unsafe { CFDictionaryGetValue(delta.as_ptr(), self.channels_key.as_ptr()) };
        if array.is_null() {
            return (0, Vec::new());
        }
        // SAFETY: `array` is the live channel array of `delta`.
        let count = unsafe { CFArrayGetCount(array) };
        let total = usize::try_from(count).unwrap_or(0);
        let mut out = Vec::new();
        for index in 0..count.max(0) {
            // SAFETY: `index` is inside the array; the element is borrowed.
            let channel = unsafe { CFArrayGetValueAtIndex(array, index) };
            if channel.is_null() {
                continue;
            }
            // SAFETY: `channel` is a live channel of `delta`; the name is
            // borrowed from it.
            let name = unsafe { cf_string_value(IOReportChannelGetChannelName(channel), 256) };
            let mut read = ReportChannel {
                name,
                ..ReportChannel::default()
            };
            match select(&read.name, total) {
                ChannelRead::Skip => continue,
                ChannelRead::Simple => {
                    // SAFETY: as above; the unit label is borrowed and the
                    // value read by index 0, as Python reads it.
                    unsafe {
                        read.unit = cf_string_value(IOReportChannelGetUnitLabel(channel), 256);
                        read.value = IOReportSimpleGetIntegerValue(channel, 0);
                    }
                }
                ChannelRead::States => {
                    // SAFETY: as above; state names are borrowed and every
                    // index is below the count the channel reports.
                    unsafe {
                        let state_count = IOReportStateGetCount(channel);
                        for state in 0..state_count.max(0) {
                            let state_name =
                                cf_string_value(IOReportStateGetNameForIndex(channel, state), 256);
                            let residency = IOReportStateGetResidency(channel, state);
                            read.states.push((state_name, residency));
                        }
                    }
                }
            }
            out.push(read);
        }
        (total, out)
    }
}

/// `IOReportCreateSamplesDelta(prev, now)`: the change between two samples
/// of one subscription.
pub(crate) fn samples_delta(prev: &CfRef, now: &CfRef) -> Option<CfRef> {
    // SAFETY: both samples are live; a "Create" call returns a +1 reference
    // (or null).
    unsafe {
        CfRef::from_create(IOReportCreateSamplesDelta(
            prev.as_ptr(),
            now.as_ptr(),
            ptr::null(),
        ))
    }
}

/// Python's `_discover_gpu_pstates_iokit` walk: every `AppleARMIODevice`
/// named `pmgr` or `pmgr@…`, each `candidates` property not found yet read
/// as `CFData` bytes (empty data skipped), stopping after the entry that
/// held the first candidate. Every `IOKit` object is released.
pub(crate) fn pmgr_properties(candidates: &[&str]) -> Vec<(String, Vec<u8>)> {
    let mut found: Vec<(String, Vec<u8>)> = Vec::new();
    // SAFETY: a static NUL-terminated class name; the dictionary returned is
    // +1 and consumed below.
    let matching = unsafe { IOServiceMatching(c"AppleARMIODevice".as_ptr()) };
    if matching.is_null() {
        return found;
    }
    let mut iterator: u32 = 0;
    // SAFETY: `matching` is a live dictionary whose one reference this call
    // consumes, success or not; `iterator` is a valid out-pointer.
    let rc = unsafe { IOServiceGetMatchingServices(0, matching, &raw mut iterator) };
    if rc != 0 || iterator == 0 {
        if iterator != 0 {
            // SAFETY: the iterator is ours to release.
            unsafe { IOObjectRelease(iterator) };
        }
        return found;
    }
    loop {
        // SAFETY: `iterator` is live; the entry returned is ours to release.
        let entry = unsafe { IOIteratorNext(iterator) };
        if entry == 0 {
            break;
        }
        let done = read_pmgr_entry(entry, candidates, &mut found);
        // SAFETY: the entry is ours and released once.
        unsafe { IOObjectRelease(entry) };
        if done {
            break;
        }
    }
    // SAFETY: the iterator is ours and released once.
    unsafe { IOObjectRelease(iterator) };
    found
}

/// One registry entry of [`pmgr_properties`]: read its candidate properties
/// when it is a `pmgr` node, and say whether the first candidate is found.
fn read_pmgr_entry(entry: u32, candidates: &[&str], found: &mut Vec<(String, Vec<u8>)>) -> bool {
    let mut name: [c_char; 128] = [0; 128];
    // SAFETY: `entry` is live and `name` is the 128-byte `io_name_t` buffer
    // the call writes a NUL-terminated name into.
    if unsafe { IORegistryEntryGetName(entry, name.as_mut_ptr()) } != 0 {
        return false;
    }
    let end = name
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(name.len());
    let bytes: Vec<u8> = name[..end]
        .iter()
        .map(|&byte| byte.cast_unsigned())
        .collect();
    let name = String::from_utf8_lossy(&bytes).to_lowercase();
    if name != "pmgr" && !name.starts_with("pmgr@") {
        return false;
    }
    for prop in candidates {
        if found.iter().any(|(key, _)| key == prop) {
            continue;
        }
        let Some(key) = cf_string(prop) else {
            continue;
        };
        // SAFETY: `entry` and `key` are live; a "Create" call returns a +1
        // reference (or null).
        let value = unsafe {
            CfRef::from_create(IORegistryEntryCreateCFProperty(
                entry,
                key.as_ptr(),
                ptr::null(),
                0,
            ))
        };
        let Some(value) = value else {
            continue;
        };
        // SAFETY: a type-id read takes no arguments.
        if value.type_id() == unsafe { CFDataGetTypeID() } {
            // SAFETY: `value` is a live CFData; its byte pointer is valid
            // for `length` bytes while `value` lives, and is copied here.
            let bytes = unsafe {
                let length = CFDataGetLength(value.as_ptr());
                let data = CFDataGetBytePtr(value.as_ptr());
                match usize::try_from(length) {
                    Ok(length) if length > 0 && !data.is_null() => {
                        Some(std::slice::from_raw_parts(data, length).to_vec())
                    }
                    _ => None,
                }
            };
            if let Some(bytes) = bytes {
                found.push(((*prop).to_owned(), bytes));
            }
        }
    }
    candidates
        .first()
        .is_some_and(|first| found.iter().any(|(key, _)| key == first))
}

/// Python's `_SMCKeyData`: the `AppleSMC` user client's 80-byte argument.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SmcKeyData {
    key: u32,
    _vers: [u8; 6],
    _p_limit_data: [u8; 16],
    key_info_data_size: u32,
    key_info_data_type: u32,
    _key_info_data_attributes: u8,
    _pad1: [u8; 3],
    result: u8,
    _status: u8,
    data8: u8,
    _pad2: u8,
    data32: u32,
    bytes: [u8; 32],
}

const _: () = assert!(size_of::<SmcKeyData>() == 80);

/// The `AppleSMC` commands this crate sends: reads only. There is no write
/// command, so a key write cannot be expressed.
#[derive(Clone, Copy)]
#[repr(u8)]
enum SmcCommand {
    /// `kSMCReadKey`.
    ReadKey = 5,
    /// `kSMCGetKeyFromIndex`.
    GetKeyFromIndex = 8,
    /// `kSMCGetKeyInfo`.
    GetKeyInfo = 9,
}

/// `kSMCHandleYPCEvent`, the user client's one struct method.
const SMC_HANDLE_YPC_EVENT: u32 = 2;

/// A key's size and four-character data type, from `kSMCGetKeyInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SmcKeyInfo {
    /// `keyInfo.dataSize`.
    pub(crate) data_size: u32,
    /// `keyInfo.dataType`, big-endian four characters.
    pub(crate) data_type: u32,
}

/// An open `AppleSMC` user client, closed (and its service released) on
/// drop. It only ever sends the read commands of [`SmcCommand`].
pub(crate) struct SmcConnection {
    service: u32,
    connection: u32,
}

impl SmcConnection {
    /// Python's `IOServiceGetMatchingService(0, IOServiceMatching("AppleSMC"))`
    /// then `IOServiceOpen(svc, mach_task_self(), 0, &conn)`; `None` when
    /// either fails.
    pub(crate) fn open() -> Option<Self> {
        // SAFETY: a static NUL-terminated class name; the +1 dictionary is
        // consumed by the next call.
        let matching = unsafe { IOServiceMatching(c"AppleSMC".as_ptr()) };
        if matching.is_null() {
            return None;
        }
        // SAFETY: `matching` is live and this call consumes its reference.
        let service = unsafe { IOServiceGetMatchingService(0, matching) };
        if service == 0 {
            return None;
        }
        let mut connection: u32 = 0;
        // SAFETY: `service` is live and `connection` a valid out-pointer;
        // type 0 is the plain user client every SMC reader opens.
        let kr = unsafe { IOServiceOpen(service, mach_task_self(), 0, &raw mut connection) };
        if kr != 0 || connection == 0 {
            // SAFETY: each handle is ours and released once.
            unsafe {
                if connection != 0 {
                    IOServiceClose(connection);
                }
                IOObjectRelease(service);
            }
            return None;
        }
        Some(Self {
            service,
            connection,
        })
    }

    /// One struct-method call; `None` when the call fails or the SMC's
    /// `result` byte is not 0.
    fn call(
        &self,
        command: SmcCommand,
        key: u32,
        data_size: u32,
        index: u32,
    ) -> Option<SmcKeyData> {
        let input = SmcKeyData {
            key,
            key_info_data_size: data_size,
            data8: command as u8,
            data32: index,
            ..SmcKeyData::default()
        };
        let mut output = SmcKeyData::default();
        let mut output_size = size_of::<SmcKeyData>();
        // SAFETY: the connection is open; `input` and `output` are 80-byte
        // `repr(C)` structures alive for the call and `output_size` says how
        // many bytes the kernel may write. The command is one of the reads.
        let kr = unsafe {
            IOConnectCallStructMethod(
                self.connection,
                SMC_HANDLE_YPC_EVENT,
                (&raw const input).cast(),
                size_of::<SmcKeyData>(),
                (&raw mut output).cast(),
                &raw mut output_size,
            )
        };
        (kr == 0 && output.result == 0).then_some(output)
    }

    /// `kSMCGetKeyInfo` for `key` (big-endian four characters).
    pub(crate) fn key_info(&self, key: u32) -> Option<SmcKeyInfo> {
        self.call(SmcCommand::GetKeyInfo, key, 0, 0)
            .map(|out| SmcKeyInfo {
                data_size: out.key_info_data_size,
                data_type: out.key_info_data_type,
            })
    }

    /// `kSMCReadKey` for `key`, asking for `data_size` bytes: the 32-byte
    /// payload.
    pub(crate) fn read_key(&self, key: u32, data_size: u32) -> Option<[u8; 32]> {
        self.call(SmcCommand::ReadKey, key, data_size, 0)
            .map(|out| out.bytes)
    }

    /// `kSMCGetKeyFromIndex`: the key at `index`.
    pub(crate) fn key_at_index(&self, index: u32) -> Option<u32> {
        self.call(SmcCommand::GetKeyFromIndex, 0, 0, index)
            .map(|out| out.key)
    }
}

impl Drop for SmcConnection {
    fn drop(&mut self) {
        // SAFETY: both handles are ours and released once.
        unsafe {
            IOServiceClose(self.connection);
            IOObjectRelease(self.service);
        }
    }
}

/// Python's `_read_iohid_die_temp_c` reads: the `IOHIDEventSystemClient`
/// services matching usage page `0xFF00`, usage 5 (the PMU temperature
/// sensors), each as `(Product, temperature)`; the temperature is `None` when
/// the service gives no event. `None` when the client or its service list
/// cannot be made.
pub(crate) fn hid_temperature_services() -> Option<Vec<(String, Option<f64>)>> {
    const EVENT_TEMPERATURE: i64 = 15;
    const FIELD_TEMPERATURE: i32 = 15 << 16;
    let page: i32 = 0xFF00;
    let usage: i32 = 5;
    // SAFETY: the callbacks are CoreFoundation's own statics, passed by
    // address; a "Create" call returns a +1 reference (or null).
    let matching = unsafe {
        CfRef::from_create(CFDictionaryCreateMutable(
            ptr::null(),
            2,
            &raw const kCFTypeDictionaryKeyCallBacks,
            &raw const kCFTypeDictionaryValueCallBacks,
        ))
    }?;
    let page_key = cf_string("PrimaryUsagePage")?;
    let usage_key = cf_string("PrimaryUsage")?;
    let product_key = cf_string("Product")?;
    // SAFETY: each value points at a live `i32`, as `kCFNumberSInt32Type`
    // reads; a "Create" call returns a +1 reference (or null).
    let (page_num, usage_num) = unsafe {
        (
            CfRef::from_create(CFNumberCreate(
                ptr::null(),
                CF_NUMBER_SINT32,
                (&raw const page).cast(),
            )),
            CfRef::from_create(CFNumberCreate(
                ptr::null(),
                CF_NUMBER_SINT32,
                (&raw const usage).cast(),
            )),
        )
    };
    let (page_num, usage_num) = (page_num?, usage_num?);
    // SAFETY: the dictionary is mutable and every key and value is a live
    // CoreFoundation object the dictionary retains.
    unsafe {
        CFDictionarySetValue(matching.as_ptr(), page_key.as_ptr(), page_num.as_ptr());
        CFDictionarySetValue(matching.as_ptr(), usage_key.as_ptr(), usage_num.as_ptr());
    }
    // SAFETY: a null allocator is the default; the client is +1 (or null).
    let client = unsafe { CfRef::from_create(IOHIDEventSystemClientCreate(ptr::null())) }?;
    // SAFETY: the client and the matching dictionary are live; the copied
    // service array is +1 (or null).
    let services = unsafe {
        IOHIDEventSystemClientSetMatching(client.as_ptr(), matching.as_ptr());
        CfRef::from_create(IOHIDEventSystemClientCopyServices(client.as_ptr()))
    }?;
    // SAFETY: `services` is a live array.
    let count = unsafe { CFArrayGetCount(services.as_ptr()) };
    let mut out = Vec::new();
    for index in 0..count.max(0) {
        // SAFETY: `index` is inside the array; the service is borrowed. The
        // copied property and event are +1 references (or null) and the
        // event is only read while it lives.
        let reading = unsafe {
            let service = CFArrayGetValueAtIndex(services.as_ptr(), index);
            if service.is_null() {
                continue;
            }
            let name_ref = CfRef::from_create(IOHIDServiceClientCopyProperty(
                service,
                product_key.as_ptr(),
            ));
            let name = name_ref
                .as_ref()
                .map_or_else(String::new, |name| cf_string_value(name.as_ptr(), 256));
            drop(name_ref);
            let event = CfRef::from_create(IOHIDServiceClientCopyEvent(
                service,
                EVENT_TEMPERATURE,
                0,
                0,
            ));
            let value = event
                .as_ref()
                .map(|event| IOHIDEventGetFloatValue(event.as_ptr(), FIELD_TEMPERATURE));
            (name, value)
        };
        out.push(reading);
    }
    Some(out)
}

/// One section's `LowPowerMode` and `HighPowerMode` of the active power
/// management preferences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PmSection {
    /// `LowPowerMode` read as a 64-bit integer.
    pub(crate) low_power_mode: Option<i64>,
    /// `HighPowerMode` read as a 64-bit integer.
    pub(crate) high_power_mode: Option<i64>,
}

/// Python's `_read_powermodes_iokit` reads: the `sections` of
/// `IOPMCopyActivePMPreferences()` (else `IOPMCopyPMPreferences()`), each
/// `None` when missing or not a dictionary. `None` when neither function
/// exists, the copy is null or not a dictionary.
pub(crate) fn active_pm_sections(sections: &[&str]) -> Option<Vec<Option<PmSection>>> {
    type CopyPreferences = unsafe extern "C" fn() -> CfTypeRef;
    let mut raw = lookup_symbol(c"IOPMCopyActivePMPreferences");
    if raw.is_null() {
        raw = lookup_symbol(c"IOPMCopyPMPreferences");
    }
    if raw.is_null() {
        return None;
    }
    // SAFETY: both symbols are IOKit's `CFDictionaryRef f(void)` "Copy"
    // functions, so the pointer has this type and the result is +1 (or null).
    let prefs = unsafe {
        let copy = std::mem::transmute::<*mut c_void, CopyPreferences>(raw);
        CfRef::from_create(copy())
    }?;
    // SAFETY: type-id reads take no arguments.
    let (dict_tid, num_tid) = unsafe { (CFDictionaryGetTypeID(), CFNumberGetTypeID()) };
    if prefs.type_id() != dict_tid {
        return None;
    }
    let read_int = |dict: CfTypeRef, key_name: &str| -> Option<i64> {
        let key = cf_string(key_name)?;
        // SAFETY: `dict` is a live dictionary borrowed from `prefs` and `key`
        // a live CFString; the value is borrowed and checked to be a number
        // before `CFNumberGetValue` writes an `i64` into `out`.
        unsafe {
            let value = CFDictionaryGetValue(dict, key.as_ptr());
            if value.is_null() || CFGetTypeID(value) != num_tid {
                return None;
            }
            let mut out: i64 = 0;
            (CFNumberGetValue(value, CF_NUMBER_SINT64, (&raw mut out).cast()) != 0).then_some(out)
        }
    };
    let read_section = |section_name: &str| -> Option<PmSection> {
        let key = cf_string(section_name)?;
        // SAFETY: `prefs` is a live dictionary and `key` a live CFString; the
        // section is borrowed from `prefs`.
        let section = unsafe { CFDictionaryGetValue(prefs.as_ptr(), key.as_ptr()) };
        // SAFETY: a non-null section is a live CoreFoundation object.
        if section.is_null() || unsafe { CFGetTypeID(section) } != dict_tid {
            return None;
        }
        Some(PmSection {
            low_power_mode: read_int(section, "LowPowerMode"),
            high_power_mode: read_int(section, "HighPowerMode"),
        })
    };
    Some(sections.iter().map(|name| read_section(name)).collect())
}

/// Python's `_read_active_power_source_iokit` read: the bytes
/// `IOPSGetProvidingPowerSourceType(IOPSCopyPowerSourcesInfo())` writes into
/// a 128-byte buffer, up to the first NUL. `None` when either function is
/// missing or any step fails.
pub(crate) fn providing_power_source_type() -> Option<Vec<u8>> {
    type CopyInfo = unsafe extern "C" fn() -> CfTypeRef;
    type GetType = unsafe extern "C" fn(CfTypeRef) -> CfTypeRef;
    let copy_raw = lookup_symbol(c"IOPSCopyPowerSourcesInfo");
    let get_raw = lookup_symbol(c"IOPSGetProvidingPowerSourceType");
    if copy_raw.is_null() || get_raw.is_null() {
        return None;
    }
    // SAFETY: these IOKit symbols are `CFTypeRef IOPSCopyPowerSourcesInfo(void)`
    // ("Copy": +1 or null) and `CFStringRef
    // IOPSGetProvidingPowerSourceType(CFTypeRef)` ("Get": borrowed from the
    // blob, read while the blob lives).
    unsafe {
        let copy = std::mem::transmute::<*mut c_void, CopyInfo>(copy_raw);
        let get_type = std::mem::transmute::<*mut c_void, GetType>(get_raw);
        let blob = CfRef::from_create(copy())?;
        let source = get_type(blob.as_ptr());
        cf_string_bytes(source, 128)
    }
}

/// Python's `_sysctlbyname_str` read: the value of the string sysctl `name`
/// (sized by a first call, read by a second) up to its first NUL; `None`
/// when either call fails or the size is 0. Never sets a value.
pub(crate) fn sysctl_bytes(name: &str) -> Option<Vec<u8>> {
    let key = CString::new(name).ok()?;
    let mut size: usize = 0;
    // SAFETY: `key` is NUL-terminated; a null `oldp` asks only for the size;
    // `newp` is null, so nothing is written.
    let rc = unsafe {
        sysctlbyname(
            key.as_ptr(),
            ptr::null_mut(),
            &raw mut size,
            ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size == 0 {
        return None;
    }
    let mut buffer = vec![0_u8; size];
    // SAFETY: `buffer` holds `size` writable bytes, and `size` says so;
    // `newp` is null, so nothing is written.
    let rc = unsafe {
        sysctlbyname(
            key.as_ptr(),
            buffer.as_mut_ptr().cast(),
            &raw mut size,
            ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    let end = buffer
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(buffer.len());
    buffer.truncate(end);
    Some(buffer)
}

/// Python's `notify_thermal_pressure_reader` setup: a notify(3) token
/// registered (check-only) for `kOSThermalNotificationPressureLevelName`;
/// `None` when the name is null or empty or registration fails.
pub(crate) fn thermal_pressure_token() -> Option<i32> {
    // SAFETY: libSystem's constant `const char *const`, read by value.
    let name = unsafe { kOSThermalNotificationPressureLevelName };
    if name.is_null() {
        return None;
    }
    // SAFETY: a non-null constant C string, read up to its NUL.
    if unsafe { CStr::from_ptr(name) }.is_empty() {
        return None;
    }
    let mut token: c_int = 0;
    // SAFETY: `name` is NUL-terminated and `token` a valid out-pointer;
    // `notify_register_check` only creates a process-local token.
    let status = unsafe { notify_register_check(name, &raw mut token) };
    (status == 0).then_some(token)
}

/// `notify_get_state(token)`: the state, or the non-zero status.
pub(crate) fn notify_state(token: i32) -> Result<u64, u32> {
    let mut state: u64 = 0;
    // SAFETY: `state` is a valid out-pointer; reading a token's state has no
    // side effect.
    let status = unsafe { notify_get_state(token, &raw mut state) };
    if status == 0 { Ok(state) } else { Err(status) }
}

/// `access(path, X_OK) == 0`: Python's `os.access(path, os.X_OK)`. A path
/// holding a NUL is not executable.
pub(crate) fn is_executable(path: &Path) -> bool {
    let Ok(path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `path` is NUL-terminated for the call; `access` only checks.
    unsafe { access(path.as_ptr(), X_OK) == 0 }
}
