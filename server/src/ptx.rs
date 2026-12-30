//! PTX static validation per PROTOCOL.md section 3 (`LOADED`).
//!
//! After removing comments, refuses:
//! - Any whole word `.global` or `.common` where the preceding word is not `.ptr`
//!   (allows instructions like `ld.global.f32` and params like `.param .u64 .ptr .global .align 4 x`).
//! - Any `.extern` declaration except the function `__assertfail`.

/// Validate PTX text bytes before passing them to `cuModuleLoadData`.
pub fn validate_ptx(ptx: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(ptx).map_err(|_| "PTX is not valid UTF-8".to_owned())?;
    let stripped = strip_comments(text);
    let tokens = tokenize(&stripped);

    let mut prev_word: Option<&str> = None;
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            Token::Word(w) => {
                if w == ".common" {
                    return Err("PTX contains a .common declaration".into());
                }
                if w == ".global" && prev_word != Some(".ptr") {
                    return Err("PTX contains a module variable in .global".into());
                }
                if w == ".extern" {
                    if !is_extern_assertfail(&tokens[i + 1..]) {
                        return Err("PTX contains an unsupported .extern declaration".into());
                    }
                }
                prev_word = Some(w);
            }
            Token::Punct(_) => {
                // Punctuation breaks word adjacency so e.g. `.ptr; .global` is not treated as `.ptr .global`.
                prev_word = None;
            }
        }
        i += 1;
    }

    Ok(())
}

/// Remove `// ...` and `/* ... */` comments while preserving string literals.
fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            // Preserve string literal contents as spaces so tokens inside strings don't trigger rules.
            out.push(' ');
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                let ch = bytes[i];
                i += 1;
                if ch == b'"' {
                    break;
                }
            }
            out.push(' ');
        } else if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
        } else if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            } else {
                i = bytes.len();
            }
            out.push(' ');
        } else {
            // Copy one UTF-8 char.
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

#[derive(Debug, PartialEq, Eq)]
enum Token<'a> {
    Word(&'a str),
    Punct(u8),
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$' | b'%')
}

fn tokenize(s: &str) -> Vec<Token<'_>> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
        } else if is_word_byte(b) {
            let start = i;
            while i < bytes.len() && is_word_byte(bytes[i]) {
                i += 1;
            }
            out.push(Token::Word(&s[start..i]));
        } else {
            out.push(Token::Punct(b));
            i += 1;
        }
    }
    out
}

/// Check whether the tokens immediately following `.extern` declare `.func [ ( ... ) ] __assertfail`.
fn is_extern_assertfail(rest: &[Token<'_>]) -> bool {
    let mut idx = 0;
    if rest.get(idx) != Some(&Token::Word(".func")) {
        return false;
    }
    idx += 1;
    // Optional return parameter list: `(.param ...)`
    if rest.get(idx) == Some(&Token::Punct(b'(')) {
        let mut depth = 0usize;
        while idx < rest.len() {
            match rest[idx] {
                Token::Punct(b'(') => depth += 1,
                Token::Punct(b')') => {
                    depth -= 1;
                    idx += 1;
                    if depth == 0 {
                        break;
                    }
                    continue;
                }
                _ => {}
            }
            idx += 1;
        }
        if depth != 0 {
            return false;
        }
    }
    rest.get(idx) == Some(&Token::Word("__assertfail"))
}

#[cfg(test)]
mod tests {
    use super::validate_ptx;

    #[test]
    fn allows_valid_ptx_instructions_and_ptr_global_params() {
        let ptx = r#"
            .version 8.0
            .target sm_75
            .address_size 64

            // .global inside a line comment must be ignored
            /* .common and .extern .func malloc inside a block comment must be ignored */
            .extern .func __assertfail (
                .param .b64 _param_0,
                .param .b64 _param_1,
                .param .b32 _param_2,
                .param .b64 _param_3,
                .param .b64 _param_4
            );

            .visible .entry vec_add(
                .param .u64 .ptr .global .align 4 a,
                .param .u64 .ptr .global .align 4 b
            ) {
                .reg .f32 %f<3>;
                .reg .u64 %rd<3>;
                ld.param.u64 %rd1, [a];
                ld.global.f32 %f1, [%rd1];
                st.global.f32 [%rd1], %f1;
                ret;
            }
        "#;
        assert!(validate_ptx(ptx.as_bytes()).is_ok());
    }

    #[test]
    fn refuses_module_global_variable() {
        let ptx = ".version 8.0\n.target sm_75\n.visible .global .align 4 .u32 counter[1];\n";
        assert!(validate_ptx(ptx.as_bytes()).is_err());

        let ptx2 = ".version 8.0\n.global .f32 table[4] = {1.0, 2.0, 3.0, 4.0};\n";
        assert!(validate_ptx(ptx2.as_bytes()).is_err());
    }

    #[test]
    fn refuses_common_variable() {
        let ptx = ".version 8.0\n.common .align 4 .u32 scratch[16];\n";
        assert!(validate_ptx(ptx.as_bytes()).is_err());
    }

    #[test]
    fn refuses_extern_malloc_and_vprintf() {
        let ptx_malloc = ".version 8.0\n.extern .func (.param .b64 func_retval0) malloc (.param .b64 size);\n";
        assert!(validate_ptx(ptx_malloc.as_bytes()).is_err());

        let ptx_vprintf =
            ".version 8.0\n.extern .func (.param .b32 func_retval0) vprintf (.param .b64 fmt, .param .b64 args);\n";
        assert!(validate_ptx(ptx_vprintf.as_bytes()).is_err());

        let ptx_ext_global = ".version 8.0\n.extern .global .u32 foo;\n";
        assert!(validate_ptx(ptx_ext_global.as_bytes()).is_err());
    }
}
