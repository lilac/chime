//! Deterministic fuzz & malformed-input resilience tests for `chime-lexicon` binary and text
//! parsers (`clade:RFC-64` M5.6).

use chime_lexicon::{
    CompiledDict, Lexicon, parse_bdict_bytes, parse_rime_dict_yaml, parse_scel_bytes,
    parse_tsv_dict,
};

struct XorShift64(u64);

impl XorShift64 {
    const fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn fill_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let v = self.next().to_le_bytes();
            let take = (len - out.len()).min(8);
            out.extend_from_slice(&v[..take]);
        }
        out
    }
}

#[test]
fn compiled_dict_from_bytes_never_panics_on_malformed_or_mutated_inputs() {
    let mut rng = XorShift64(0x5EED_CAFE_1234_5678);
    // Empty, tiny, and valid-magic truncated buffers.
    let fixed_cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0u8; 4],
        b"CHIMED02".to_vec(),
        [b"CHIMED02".as_slice(), &[0xFF; 64]].concat(),
        [b"CHIMED02".as_slice(), &[0x00; 96]].concat(),
        [b"CHIMED01".as_slice(), &[0x7F; 128]].concat(),
    ];
    for buf in &fixed_cases {
        let _ = CompiledDict::from_bytes(buf.clone());
    }

    // 256 deterministic pseudo-random + magic-prefixed buffers of varying lengths.
    for i in 0..256usize {
        let len = usize::try_from(rng.next() % 512).unwrap_or(0);
        let mut buf = rng.fill_bytes(len);
        if i % 3 == 0 && buf.len() >= 8 {
            buf[..8].copy_from_slice(b"CHIMED02");
        }
        let _ = CompiledDict::from_bytes(buf);
    }
}

#[test]
fn third_party_importers_never_panic_on_truncated_or_random_bytes() {
    let mut rng = XorShift64(0xA11C_E550_9876_5432);
    // Scel magic prefix + random body, bdict magic prefix + random body, and arbitrary bytes.
    let scel_magic: [u8; 12] = [
        0x40, 0x15, 0x00, 0x00, 0x44, 0x43, 0x53, 0x01, 0x01, 0x00, 0x00, 0x00,
    ];
    for i in 0..192usize {
        let len = usize::try_from(rng.next() % 1024).unwrap_or(0);
        let mut buf = rng.fill_bytes(len);
        if i % 4 == 0 && buf.len() >= scel_magic.len() {
            buf[..scel_magic.len()].copy_from_slice(&scel_magic);
        } else if i % 4 == 1 && buf.len() >= 8 {
            buf[..8].copy_from_slice(b"biptbdpy");
        }
        let mut lex = Lexicon::new();
        let _ = parse_scel_bytes(&buf, &mut lex);
        let _ = parse_bdict_bytes(&buf, &mut lex);
        let lossy = String::from_utf8_lossy(&buf);
        let _ = parse_rime_dict_yaml(&lossy, &mut lex);
        let _ = parse_tsv_dict(&lossy, &mut lex);
    }
}
