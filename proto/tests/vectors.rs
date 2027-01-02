//! Checks the encoder and decoder against `vectors.txt`, which other implementations can use too.

use regraft_proto::*;

/// `vectors.txt` lines are `NAME HEX`. The hex is a whole frame.
fn vectors() -> Vec<(&'static str, Vec<u8>)> {
    include_str!("../vectors.txt")
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let (name, hex) = l.split_once(' ').unwrap();
            let byte = |i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap();
            (name, (0..hex.len()).step_by(2).map(byte).collect())
        })
        .collect()
}

#[test]
fn hello_has_a_fixed_length() {
    let (_, frame) = vectors().into_iter().find(|(name, _)| *name == "HELLO").unwrap();
    assert_eq!(frame.len(), HEADER_LEN + HELLO_LEN);
}

fn examples() -> Vec<(&'static str, Message)> {
    let a = ARENA_BASE;
    let kernel = |name: &str, args_len, args: &[(u32, u32)]| Kernel { name: name.into(), args_len, args: args.into() };
    vec![
        (
            "HELLO",
            Message::Hello { version: 1, secret: std::array::from_fn(|i| i as u8), base: a, arena_len: ARENA_LEN },
        ),
        ("LOAD", Message::Load { module: 1, ptx: b".version 7.0\n".to_vec() }),
        ("SET", Message::Set { addr: a + 256, count: 64, value: 0x3F80_0000, width: 4 }),
        ("PUT", Message::Put { addr: a, data: vec![1, 2, 3, 4, 5] }),
        ("COPY", Message::Copy { dst: a + 512, src: a, len: 256 }),
        (
            "RUN",
            Message::Run {
                module: 1,
                kernel: 1,
                grid: [4, 1, 1],
                block: [256, 1, 1],
                shared_bytes: 0,
                // A pointer, then a 32-bit integer.
                args: [&a.to_le_bytes()[..], &7u32.to_le_bytes()].concat(),
            },
        ),
        ("GET", Message::Get { addr: a, len: 5, digest: false }),
        ("GET_DIGEST", Message::Get { addr: a, len: 5, digest: true }),
        ("CHECKPOINT", Message::Checkpoint { used_len: 768 }),
        ("SYNC", Message::Sync),
        (
            "WELCOME",
            Message::Welcome {
                version: 1,
                cuda_version: 13000,
                base: a,
                arena_len: ARENA_LEN,
                session: [0xAB; 16],
                gpu: "Tesla T4".into(),
                driver: "580.82.07".into(),
            },
        ),
        (
            "LOADED",
            Message::Loaded { module: 1, kernels: vec![kernel("init", 0, &[]), kernel("step", 12, &[(0, 8), (8, 4)])] },
        ),
        ("DATA", Message::Data { offset: 0, data: vec![1, 2, 3, 4, 5] }),
        (
            "DONE",
            Message::Done {
                len: 5,
                // SHA-256 of 01 02 03 04 05
                sha256: [
                    0x74, 0xf8, 0x1f, 0xe1, 0x67, 0xd9, 0x9b, 0x4c, 0xb4, 0x1d, 0x6d, 0x0c, 0xcd, 0xa8, 0x22, 0x78,
                    0xca, 0xee, 0x9f, 0x3e, 0x2f, 0x25, 0xd5, 0xe5, 0xa3, 0x93, 0x6f, 0xf3, 0xdc, 0xec, 0x60, 0xd0,
                ],
            },
        ),
        ("SYNCED", Message::Synced),
        ("ALIVE", Message::Alive),
        (
            "ERROR",
            Message::Error {
                failed_seq: 5,
                domain: Domain::Cuda,
                fatal: true,
                code: 700,
                message: "cuLaunchKernel".into(),
            },
        ),
    ]
}

/// One session in which each reply answers the request before it. Returns name, seq, chain, message.
fn session() -> Vec<(&'static str, u64, u32, Message)> {
    let mut all = examples();
    let order = [
        "HELLO",
        "WELCOME",
        "LOAD",
        "LOADED",
        "SET",
        "PUT",
        "COPY",
        "RUN",
        "ALIVE",
        "GET",
        "DATA",
        "DONE",
        "GET_DIGEST",
        "CHECKPOINT",
        "SYNC",
        "SYNCED",
        "ERROR",
    ];
    let (mut next, mut chain) = (0, Chain::default());
    order
        .into_iter()
        .map(|name| {
            let m = all.remove(all.iter().position(|(n, _)| *n == name).unwrap()).1;
            if m.kind() < 0x80 {
                chain.add(&m.encode(next, 0).unwrap());
                next += 1;
                (name, next - 1, 0, m)
            } else {
                (name, next - 1, if name == "ALIVE" { 0 } else { chain.value() }, m)
            }
        })
        .collect()
}

#[test]
fn frames_match_the_vectors() {
    let (session, vectors) = (session(), vectors());
    let hex = |b: &[u8]| b.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let ours: Vec<_> = session.iter().map(|(n, s, c, m)| (*n, m.encode(*s, *c).unwrap())).collect();
    for (name, frame) in &ours {
        println!("{name} {}", hex(frame));
    }
    assert_eq!(ours, vectors);
}

#[test]
fn vectors_decode() {
    for ((name, seq, chain, message), (_, frame)) in session().into_iter().zip(vectors()) {
        let header = Header::decode(frame[..HEADER_LEN].try_into().unwrap()).unwrap();
        assert_eq!(
            header,
            Header { length: (frame.len() - HEADER_LEN) as u32, kind: message.kind(), seq, chain },
            "{name}"
        );
        assert!(Message::decode(header.kind, &frame[HEADER_LEN..]).unwrap() == message, "{name}");
    }
}

#[test]
fn a_cut_or_extended_payload_never_panics_or_passes_as_the_original() {
    for (name, m) in examples() {
        let payload = &m.encode(0, 0).unwrap()[HEADER_LEN..];
        for n in 0..payload.len() {
            assert!(Message::decode(m.kind(), &payload[..n]) != Ok(m.clone()), "{name} cut to {n}");
        }
        assert!(Message::decode(m.kind(), &[payload, &[0]].concat()) != Ok(m), "{name} with an extra byte");
    }
}

#[test]
fn limits_are_enforced() {
    let put = |n| Message::Put { addr: ARENA_BASE, data: vec![0; n] }.encode(0, 0);
    assert!(put(MAX_DATA).is_ok());
    assert!(put(MAX_DATA + 1).is_err());
    assert!(put(0).is_err());
    assert!(Message::Load { module: 1, ptx: vec![b' '; MAX_PTX] }.encode(0, 0).is_ok());
    assert!(Message::Load { module: 1, ptx: b"a\0".to_vec() }.encode(0, 0).is_err());

    let mut header = Header { length: MAX_PAYLOAD as u32, kind: 2, seq: 0, chain: 0 };
    assert!(Header::decode(&header.encode()).is_ok());
    header.length += 1;
    assert!(Header::decode(&header.encode()).is_err());
    let mut reserved = Header { length: 0, kind: 9, seq: 0, chain: 0 }.encode();
    reserved[20] = 1;
    assert!(Header::decode(&reserved).is_err());

    // A count far larger than the payload must fail quickly, not allocate.
    assert!(Message::decode(0x82, &[1, 0, 0, 0, 255, 255, 255, 255]).is_err());
    let kernel = |n: &str| Kernel { name: n.into(), args_len: 0, args: vec![] };
    assert!(Message::Loaded { module: 1, kernels: vec![kernel("b"), kernel("a")] }.encode(0, 0).is_err());
}

#[test]
fn debug_output_hides_the_secret() {
    let hello = Message::Hello { version: 1, secret: [0x5A; 32], base: 0, arena_len: 0 };
    assert_eq!(format!("{hello:?}"), "Message(type 0x01)");
}
