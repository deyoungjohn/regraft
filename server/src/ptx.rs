//! PTX static validation per PROTOCOL.md section 3 (`LOADED`).
//!
//! Refuses every control character except tab, line feed, form feed and carriage return. NVIDIA's compiler takes one
//! more of them, 0x1A, for a space, so the words here would not end where its words end.
//!
//! After removing comments, refuses:
//! - Any directive `.global` or `.common` where the preceding word is not `.ptr`
//!   (allows instructions like `ld.global.f32` and params like `.param .u64 .ptr .global .align 4 x`).
//! - Any `.extern` declaration except the function `__assertfail`.
//! - Any `.func` named like a system function of CUDA that keeps state, because `.extern` is optional there.
//!   NVIDIA's compiler also leaves every name that starts with `__cuda_syscall` to the driver, so all of those too.
//!
//! NVIDIA's compiler needs no space before a directive: `.visible.global.u32 x` and `.align 0x4.global .u32 x` declare
//! variables. So the words here end where its words end, and not only at a space.

/// They keep the heap and the printed text outside the arena.
fn is_system_function(name: &str) -> bool {
    matches!(name, "malloc" | "free" | "vprintf") || name.starts_with("__cuda_syscall")
}

/// Validate PTX text bytes before passing them to `cuModuleLoadData`.
pub fn validate_ptx(ptx: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(ptx).map_err(|_| "PTX is not valid UTF-8".to_owned())?;
    if text.bytes().any(|b| b.is_ascii_control() && !b.is_ascii_whitespace()) {
        return Err("PTX contains a control character".into());
    }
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
                    if func_name(&tokens[i + 1..]) != Some("__assertfail") {
                        return Err("PTX contains an unsupported .extern declaration".into());
                    }
                }
                if func_name(&tokens[i..]).is_some_and(is_system_function) {
                    return Err("PTX uses a function that keeps state outside the arena".into());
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
            // Words inside strings don't trigger rules. In PTX, a backslash does not keep a string from ending.
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            i += 1;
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

/// Split into words and punctuation. An instruction such as `ld.global.f32` stays one word. Everywhere else a word ends
/// before the next `.`, so that `.global.u32` becomes `.global` and `.u32`.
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
            let whole = b.is_ascii_alphabetic() && instruction_may_follow(&out);
            i += 1;
            while i < bytes.len() && is_word_byte(bytes[i]) && (whole || bytes[i] != b'.') {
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

/// Whether the next word can be an instruction: at the start of a statement, after a guard such as `@%p1` or `@!%p1`,
/// or after the numbers of `.loc 1 2 3`, which has no semicolon.
fn instruction_may_follow(before: &[Token<'_>]) -> bool {
    match before {
        [.., Token::Punct(b';' | b'{' | b'}' | b':')] => true,
        [.., Token::Punct(b'@' | b'!'), Token::Word(_)] => true,
        [.., Token::Word(w)] => w.starts_with(|c: char| c.is_ascii_digit()),
        _ => false,
    }
}

/// Skip a balanced `(...)` group starting at `tokens[0]`, returning the remaining slice.
/// Returns `None` if `tokens` does not start with `(` or if parentheses are unbalanced.
fn skip_paren_group<'a, 'b>(tokens: &'b [Token<'a>]) -> Option<&'b [Token<'a>]> {
    if tokens.first() != Some(&Token::Punct(b'(')) {
        return None;
    }
    let mut depth: usize = 0;
    for (idx, tok) in tokens.iter().enumerate() {
        match tok {
            Token::Punct(b'(') => depth += 1,
            Token::Punct(b')') => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(&tokens[idx + 1..]);
                }
            }
            _ => {}
        }
    }
    None
}

/// The name in `.func [ ( ... ) | .modifier [num] ]* NAME`, if the tokens start with that.
fn func_name<'a>(tokens: &[Token<'a>]) -> Option<&'a str> {
    let mut rest = match tokens {
        [Token::Word(".func"), rest @ ..] => rest,
        _ => return None,
    };
    loop {
        match rest.first() {
            Some(&Token::Punct(b'(')) => {
                rest = skip_paren_group(rest)?;
            }
            Some(&Token::Word(w)) if w.starts_with('.') || w.starts_with(|c: char| c.is_ascii_digit()) => {
                rest = &rest[1..];
            }
            Some(&Token::Word(name)) => return Some(name),
            _ => return None,
        }
    }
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

    // NVIDIA's compiler (libnvJitLink 12.9) accepts each of these, and its output holds the variable or the function.
    #[test]
    fn refuses_a_directive_without_a_space_before_or_after_it() {
        for declaration in [
            ".global.u32 x;",
            ".visible.global .u32 x;",
            ".weak.global.u32 x;",
            ".global.align 0x4.u32 x;",
            ".align 0x4.global .u32 x;",
            ".align 4U.global .u32 x;",
            ".global.texref x;",
            ".visible .entry k() { L: .global.u32 x; ret; }",
            ".visible .entry k() { .loc 1 2 0x3.global .u32 x; ret; }",
            ".extern.func (.param .b64 r) malloc (.param .b64 a);",
            ".extern.func(.param.b32 r)vprintf(.param.b64 a,.param.b64 b);",
        ] {
            let ptx = format!(".version 7.0\n.target sm_75\n.address_size 64\n{declaration}\n");
            assert!(validate_ptx(ptx.as_bytes()).is_err(), "{declaration}");
        }
        for start in [".target sm_75", ".target sm_75, texmode_independent", ".target sm_75\n.address_size 0x40"] {
            let ptx = format!(".version 7.0\n{start}.global .u32 x;\n");
            assert!(validate_ptx(ptx.as_bytes()).is_err(), "{start}");
        }
    }

    #[test]
    fn refuses_a_variable_after_a_string_that_ends_in_a_backslash() {
        let ptx = ".version 7.0\n.target sm_75\n.file 1 \"a\\\"\n.global .u32 x;\n.file 2 \"b\"\n";
        assert!(validate_ptx(ptx.as_bytes()).is_err());
    }

    #[test]
    fn refuses_malloc_and_vprintf_without_extern() {
        for declaration in [
            ".func (.param .b64 r) malloc (.param .b64 a);",
            ".visible .func(.param .b64 r)malloc(.param .b64 a);",
            ".weak.func (.param .b32 r) vprintf (.param .b64 a, .param .b64 b);",
            ".func free (.param .b64 a);",
            ".func (.param .b64 r) __cuda_syscall_malloc (.param .b64 a);",
            ".func(.param .b64 r)__cuda_syscall_anything(.param .b64 a);",
            ".visible.func __cuda_syscall (.param .b64 a);",
        ] {
            assert!(validate_ptx(declaration.as_bytes()).is_err(), "{declaration}");
        }
    }

    // NVIDIA's compiler (libnvJitLink 12.9) accepts all of these declarations with 0x1A, and none with the others.
    #[test]
    fn refuses_control_characters_that_are_not_spaces() {
        for c in ['\x01', '\x08', '\x0b', '\x1a', '\x1c', '\x7f'] {
            for declaration in [
                format!(".func{c}(.param .b64 r) malloc (.param .b64 a);"),
                format!(".func (.param .b64 r){c}malloc (.param .b64 a);"),
                format!(".func (.param .b64 r){c}__cuda_syscall_malloc (.param .b64 a);"),
            ] {
                assert!(validate_ptx(declaration.as_bytes()).is_err(), "{declaration:?}");
            }
        }
        assert!(validate_ptx(b".version\t7.0\r\n\x0c.target sm_75\n").is_ok());
    }

    #[test]
    fn allows_instructions_and_declarations_without_spaces() {
        let ptx = r#"
            .version 7.0
            .target sm_75
            .address_size 64
            .file 1 "malloc.global.c"
            .extern.func __assertfail(.param .b64 a, .param .b64 b, .param .b32 c, .param .b64 d, .param .b64 e);
            .func (.param .b32 r) my_malloc (.param .b32 a);
            .func (.param .b32 r) my__cuda_syscall_malloc (.param .b32 a);
            .visible .entry k(.param .u64.ptr.global.align 4 a) {
                .reg .pred p, %p<2>;
                .loc 1 2 3
                ld.global.u32 %r1, [%rd1];
                .loc 1 3 3, function_name L_name, inlined_at 1 2 3
                st.global.u32 [%rd1], %r1;
                @%p1 st.global.u32 [%rd1], %r1;
                @!p atom.global.add.u32 %r2, [%rd1], 1;
                L:ld.global.u32 %r1,[%rd1];{st.volatile.global.u32 [%rd1],%r1;}cvta.to.global.u64 %rd2,%rd1;
                ret;
            }
        "#;
        assert_eq!(validate_ptx(ptx.as_bytes()), Ok(()));
    }

    #[test]
    fn refuses_system_function_with_modifiers_or_nested_parens() {
        for declaration in [
            ".func .noreturn malloc (.param .b64 a);",
            ".func .align 4 .noreturn free (.param .b64 a);",
            ".func (.param .attribute(aligned(16)) .b64 r) malloc (.param .b64 a);",
            ".func .attribute(foo(bar)) .noreturn (.param .b32 r) vprintf (.param .b64 a, .param .b64 b);",
            ".func (.param .b64 r) .align 0x8 __cuda_syscall_malloc (.param .b64 a);",
            ".func .pragma \"nounroll\" malloc (.param .b64 a);",
            ".visible .func (.param .b64 r) .noreturn __cuda_syscall_foo (.param .b64 a);",
            ".extern .func .noreturn malloc (.param .b64 a);",
            ".extern .func (.param .attribute(aligned(16)) .b64 r) vprintf (.param .b64 a);",
        ] {
            assert!(validate_ptx(declaration.as_bytes()).is_err(), "{declaration}");
        }
        assert_eq!(super::func_name(&super::tokenize(".func (.param .b64 r malloc")), None);
        assert_eq!(super::func_name(&super::tokenize(".func .noreturn;")), None);
        assert_eq!(super::func_name(&super::tokenize(".func .align 4;")), None);
    }

    #[test]
    fn allows_valid_func_with_modifiers_and_nested_parens() {
        let ptx = r#"
            .version 8.0
            .target sm_75
            .address_size 64
            .func .noreturn my_helper (.param .b32 a);
            .func .align 4 (.param .b32 r) my_malloc (.param .b32 a);
            .func (.param .attribute(aligned(16)) .b32 r) my_func (.param .b32 a);
            .extern .func .noreturn __assertfail(.param .b64 a, .param .b64 b, .param .b32 c, .param .b64 d, .param .b64 e);
        "#;
        assert_eq!(validate_ptx(ptx.as_bytes()), Ok(()));
    }
}
