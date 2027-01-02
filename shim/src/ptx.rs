//! Reads the argument sizes of each kernel from the program's own PTX, because `cuLaunchKernel` copies that many
//! bytes out of the program's memory. A server that reports other sizes must not decide what is copied.

use std::collections::BTreeMap;

/// The argument sizes of every `.entry`, by name. `None` if its argument list is not understood.
pub fn argument_sizes(ptx: &[u8]) -> BTreeMap<Vec<u8>, Option<Vec<u32>>> {
    let mut found = BTreeMap::new();
    let mut tokens = Tokens(ptx).peekable();
    while let Some(token) = tokens.next() {
        if token != b".entry" {
            continue;
        }
        let Some(name) = tokens.next() else { break };
        let mut list = Vec::new();
        if tokens.next_if_eq(&b"(".as_slice()).is_some() {
            list.extend(tokens.by_ref().take_while(|t| t != b")"));
        }
        let sizes = match list.is_empty() {
            true => Some(Vec::new()),
            false => list.split(|t| t == b",").map(size).collect(),
        };
        found.insert(name.to_vec(), sizes);
    }
    found
}

/// The size of one argument, such as `.param .u64 .ptr .global .align 4 x` or `.param .align 8 .b8 x[24]`.
fn size(argument: &[&[u8]]) -> Option<u32> {
    let mut rest = argument.strip_prefix(&[b".param".as_slice()])?.iter();
    let mut bytes = None;
    // The name is the first word without a dot.
    loop {
        match *rest.next()? {
            b".align" => drop(rest.next()?),
            b".ptr" | b".global" | b".const" | b".shared" | b".local" => {}
            word if word.starts_with(b".") => bytes = Some(type_size(word)?),
            _ => break,
        }
    }
    let mut bytes = bytes?;
    while let Some(open) = rest.next() {
        let (count, close) = (rest.next()?, rest.next()?);
        if *open != b"[" || *close != b"]" {
            return None;
        }
        bytes = u32::checked_mul(bytes, number(count)?)?;
    }
    Some(bytes)
}

fn type_size(word: &[u8]) -> Option<u32> {
    match word {
        b".b8" | b".u8" | b".s8" => Some(1),
        b".b16" | b".u16" | b".s16" | b".f16" => Some(2),
        b".b32" | b".u32" | b".s32" | b".f32" => Some(4),
        b".b64" | b".u64" | b".s64" | b".f64" => Some(8),
        b".b128" => Some(16),
        _ => None,
    }
}

/// Decimal only. In PTX a leading zero means octal or hexadecimal, which no compiler writes here.
fn number(word: &[u8]) -> Option<u32> {
    std::str::from_utf8(word).ok().filter(|s| !s.starts_with('0'))?.parse().ok()
}

/// Words and single punctuation characters, without comments and strings. A word ends before the next `.`, because
/// NVIDIA's compiler needs no space before a directive: `.visible.entry k(.param.u64 a)` is a kernel.
struct Tokens<'a>(&'a [u8]);

impl<'a> Iterator for Tokens<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        loop {
            let text = self.0;
            let skip = match text {
                [] => return None,
                [b'/', b'/', ..] => text.iter().position(|b| *b == b'\n').unwrap_or(text.len()),
                [b'/', b'*', ..] => text[2..].windows(2).position(|w| w == b"*/").map_or(text.len(), |i| i + 4),
                // In PTX, a backslash does not keep a string from ending.
                [b'"', ..] => text[1..].iter().position(|b| *b == b'"').map_or(text.len(), |i| i + 2),
                [b, ..] if b.is_ascii_whitespace() => 1,
                _ => {
                    let word = |b: &u8| b.is_ascii_alphanumeric() || b"_$%".contains(b);
                    let more = text[1..].iter().take_while(|b| word(b)).count();
                    let end = if text[0] == b'.' || word(&text[0]) { 1 + more } else { 1 };
                    self.0 = &text[end..];
                    return Some(&text[..end]);
                }
            };
            self.0 = &text[skip..];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes(ptx: &str, name: &str) -> Option<Vec<u32>> {
        argument_sizes(ptx.as_bytes()).remove(name.as_bytes()).expect("the kernel is found")
    }

    #[test]
    fn reads_every_kind_of_argument() {
        let ptx = r#"
            // .entry comment(.param .u8 a)
            /* .entry block(.param .u8 a) */
            .file 1 ".entry quoted("
            .func helper(.param .u32 a) { ret; }
            .visible .entry all(
                .param .u64 .ptr .global .align 4 a, // ) and ,
                .param .u32 b,
                .param .align 8 .b8 c[24],
                .param .u64 .ptr d,
                .param .f16 $e[2][3]
            )
            .maxntid 1, 2, 3
            { ld.param.u32 %r1, [b]; ret; }
            .entry empty() { ret; }
            .weak .entry bare { ret; }"#;
        assert_eq!(sizes(ptx, "all"), Some(vec![8, 4, 24, 8, 12]));
        assert_eq!(sizes(ptx, "empty"), Some(vec![]));
        assert_eq!(sizes(ptx, "bare"), Some(vec![]));
        assert_eq!(argument_sizes(ptx.as_bytes()).len(), 3);
    }

    /// NVIDIA's compiler (libnvJitLink 12.9) accepts each of these, with these arguments.
    #[test]
    fn words_and_strings_end_where_they_do_in_ptx() {
        for (ptx, arguments) in [
            (r#".file 1 "C:\src\" .visible .entry k(.param .u32 a) { ret; }"#, vec![4]),
            (r#".file 1 "\" .entry k(.param .u32 a) { ret; } .file 2 ".entry k(.param .u64 a)""#, vec![4]),
            (r#".file 1 "a\\".visible.entry k(.param.u32 a) { ret; }"#, vec![4]),
            (".visible.entry k(.param.u64.ptr.global.align 4 a,.param .align 0x4.b8 b[24]) { ret; }", vec![8, 24]),
            (".weak.entry k.maxntid 1, 2, 3 { ret; }", vec![]),
        ] {
            assert_eq!(sizes(ptx, "k"), Some(arguments), "{ptx}");
            assert_eq!(argument_sizes(ptx.as_bytes()).len(), 1, "{ptx}");
        }
    }

    #[test]
    fn does_not_guess() {
        for bad in [
            ".param .texref t",
            ".param .b8 a[]",
            ".param .b8 a[010]",
            ".param .u32",
            "u32 a",
            ".param .b64 a[4294967295]",
        ] {
            assert_eq!(sizes(&format!(".entry k({bad}) {{}}"), "k"), None, "{bad}");
        }
        for broken in ["", ".entry", ".entry k(", "/*", "/", "\"\\", ".entry k(.param"] {
            argument_sizes(broken.as_bytes());
        }
    }

    #[test]
    fn reads_the_programs_in_this_repository() {
        let demo = include_str!("../../demo/transformer/kernels.ptx");
        assert_eq!(sizes(demo, "matmul"), Some(vec![8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4]));
        for ptx in
            [demo, include_str!("../../tests/programs/stress.ptx"), include_str!("../../tests/programs/vary.ptx")]
        {
            let found = argument_sizes(ptx.as_bytes());
            assert_eq!(found.len(), ptx.matches(".entry").count());
            assert!(found.values().all(Option::is_some));
        }
    }
}
