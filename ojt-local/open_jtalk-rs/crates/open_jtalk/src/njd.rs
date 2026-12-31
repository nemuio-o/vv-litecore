use super::*;
use std::{mem::MaybeUninit, os::raw::c_char};

#[derive(Default)]
pub struct Njd(Option<open_jtalk_sys::NJD>);

unsafe impl resources::Resource for Njd {
    unsafe fn initialize(&mut self) -> bool {
        if self.0.is_some() {
            panic!("njd already initialized");
        }
        let njd = {
            let mut njd = MaybeUninit::<open_jtalk_sys::NJD>::uninit();
            open_jtalk_sys::NJD_initialize(njd.as_mut_ptr());
            njd.assume_init()
        };
        self.0 = Some(njd);
        true
    }
    unsafe fn clear(&mut self) -> bool {
        open_jtalk_sys::NJD_clear(self.as_raw_ptr());
        self.0 = None;
        true
    }
}

// SAFETY: `Send`と対立する性質はないはず。
unsafe impl Send for Njd {}

impl Njd {
    pub(crate) unsafe fn as_raw_ptr(&self) -> *mut open_jtalk_sys::NJD {
        if self.0.is_none() {
            panic!("uninitialized njd");
        }
        self.0.as_ref().unwrap() as *const open_jtalk_sys::NJD as *mut open_jtalk_sys::NJD
    }

    pub fn set_pronunciation(&mut self) {
        unsafe { open_jtalk_sys::njd_set_pronunciation(self.as_raw_ptr()) }
    }

    pub fn set_digit(&mut self) {
        unsafe { open_jtalk_sys::njd_set_digit(self.as_raw_ptr()) }
    }

    pub fn set_accent_type(&mut self) {
        unsafe { open_jtalk_sys::njd_set_accent_type(self.as_raw_ptr()) }
    }

    pub fn set_accent_phrase(&mut self) {
        unsafe { open_jtalk_sys::njd_set_accent_phrase(self.as_raw_ptr()) }
    }

    pub fn set_unvoiced_vowel(&mut self) {
        unsafe { open_jtalk_sys::njd_set_unvoiced_vowel(self.as_raw_ptr()) }
    }

    pub fn set_long_vowel(&mut self) {
        unsafe { open_jtalk_sys::njd_set_long_vowel(self.as_raw_ptr()) }
    }

    pub fn refresh(&mut self) {
        unsafe { open_jtalk_sys::NJD_refresh(self.as_raw_ptr()) }
    }

    pub fn mecab2njd(&mut self, mecab_feature: &MecabFeature, mecab_feature_size: i32) {
        unsafe {
            open_jtalk_sys::mecab2njd(
                self.as_raw_ptr(),
                mecab_feature as *const MecabFeature as *mut *mut c_char,
                mecab_feature_size,
            )
        }
    }

    /// NJD リンクトリストの各形態素ノードをゼロアロケーションで走査するイテレータ。
    pub fn iter_nodes(&self) -> NjdNodeIter<'_> {
        let head = unsafe { (*self.as_raw_ptr()).head };
        NjdNodeIter {
            next: head,
            _marker: std::marker::PhantomData,
        }
    }
}

/// `NJDNode` の読み取り専用ビュー（ゼロアロケーション）。
#[derive(Clone, Copy)]
pub struct NjdNodeRef<'a> {
    ptr: *const open_jtalk_sys::NJDNode,
    _marker: std::marker::PhantomData<&'a open_jtalk_sys::NJDNode>,
}

impl<'a> NjdNodeRef<'a> {
    #[inline]
    fn cstr_to_str(ptr: *const c_char) -> &'a str {
        if ptr.is_null() {
            return "";
        }
        // SAFETY: Open JTalk NJDNode stores valid NUL-terminated UTF-8 strings.
        unsafe { std::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .unwrap_or("")
    }

    #[inline]
    pub fn string(self) -> &'a str {
        Self::cstr_to_str(unsafe { (*self.ptr).string })
    }

    #[inline]
    pub fn pos(self) -> &'a str {
        Self::cstr_to_str(unsafe { (*self.ptr).pos })
    }

    #[inline]
    pub fn pos_group1(self) -> &'a str {
        Self::cstr_to_str(unsafe { (*self.ptr).pos_group1 })
    }

    #[inline]
    pub fn ctype(self) -> &'a str {
        Self::cstr_to_str(unsafe { (*self.ptr).ctype })
    }

    #[inline]
    pub fn cform(self) -> &'a str {
        Self::cstr_to_str(unsafe { (*self.ptr).cform })
    }

    #[inline]
    pub fn orig(self) -> &'a str {
        Self::cstr_to_str(unsafe { (*self.ptr).orig })
    }

    #[inline]
    pub fn mora_size(self) -> i32 {
        unsafe { (*self.ptr).mora_size }
    }

    #[inline]
    pub fn chain_flag(self) -> i32 {
        unsafe { (*self.ptr).chain_flag }
    }
}

pub struct NjdNodeIter<'a> {
    next: *const open_jtalk_sys::NJDNode,
    _marker: std::marker::PhantomData<&'a open_jtalk_sys::NJDNode>,
}

impl<'a> Iterator for NjdNodeIter<'a> {
    type Item = NjdNodeRef<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next.is_null() {
            return None;
        }
        let cur = self.next;
        self.next = unsafe { (*cur).next };
        Some(NjdNodeRef {
            ptr: cur,
            _marker: std::marker::PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use camino::Utf8Path;
    use resources::Resource as _;
    #[rstest]
    fn njd_initialize_and_clear_works() {
        let mut njd = Njd::default();
        unsafe {
            assert!(njd.initialize());
            assert!(njd.clear());
        }
    }

    #[rstest]
    fn njd_set_pronunciation_works() {
        let mut njd = ManagedResource::<Njd>::initialize();
        njd.set_pronunciation();
    }

    #[rstest]
    fn njd_set_digit_works() {
        let mut njd = ManagedResource::<Njd>::initialize();
        njd.set_digit();
    }

    #[rstest]
    fn njd_set_accent_type_works() {
        let mut njd = ManagedResource::<Njd>::initialize();
        njd.set_accent_type();
    }

    #[rstest]
    fn njd_set_accent_phrase_works() {
        let mut njd = ManagedResource::<Njd>::initialize();
        njd.set_accent_phrase();
    }

    #[rstest]
    fn njd_set_unvoiced_vowel_works() {
        let mut njd = ManagedResource::<Njd>::initialize();
        njd.set_unvoiced_vowel();
    }
    #[rstest]
    fn njd_set_long_vowel_works() {
        let mut njd = ManagedResource::<Njd>::initialize();
        njd.set_long_vowel();
    }
    #[rstest]
    fn njd_refresh_works() {
        let mut njd = ManagedResource::<Njd>::initialize();
        njd.refresh();
    }

    #[rstest]
    fn njd_mecab2njd_works() {
        let mut njd = ManagedResource::<Njd>::initialize();
        let mut mecab = ManagedResource::<Mecab>::initialize();

        mecab
            .load(
                Utf8Path::new(std::env!("CARGO_MANIFEST_DIR"))
                    .join("src/mecab/testdata/mecab_load"),
            )
            .unwrap();
        let s = text2mecab("h^o-d+e=s/A:2+3+2/B:22-xx_xx/C:10_7+2/D:xx+xx_xx/E:5_5!0_xx-0/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4@2+1&2-1|6+4/J:xx_xx/K:2+2-9").unwrap();
        assert!(mecab.analysis(s));
        njd.mecab2njd(mecab.get_feature().unwrap(), mecab.get_size());
    }
}
