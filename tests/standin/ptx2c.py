#!/usr/bin/env python3
"""Translate PTX text to C, so that the CPU stand-in driver can run it.

Covers the instructions that the kernels in this repo and tinygrad's use, and refuses everything else, such
as atomics. The .approx instructions give the CPU's result, which differs from a GPU's in the last bits.
"""
import re
import sys

C_TYPE = {"b8": "uint8_t", "u8": "uint8_t", "s8": "int8_t", "b16": "uint16_t", "u16": "uint16_t", "s16": "int16_t",
          "b32": "uint32_t", "u32": "uint32_t", "s32": "int32_t", "b64": "uint64_t", "u64": "uint64_t",
          "s64": "int64_t", "f32": "float", "f64": "double", "pred": "_Bool"}
SIZE = {t: 1 if t == "pred" else int(t[1:]) // 8 for t in C_TYPE}
WIDE = {"u16": "u32", "s16": "s32", "u32": "u64", "s32": "s64"}
COMPARE = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
BINARY = {"add": "+", "sub": "-", "div": "/", "rem": "%", "and": "&", "or": "|", "xor": "^"}
SPECIAL = {f"%{name}.{axis}": f"T->{name}[{i}]" for name in ("tid", "ntid", "ctaid", "nctaid")
           for i, axis in enumerate("xyz")}
SPECIAL |= {"%clock64": "clock_now()", "%globaltimer": "clock_now()"}

PRELUDE = """
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <stdlib.h>
typedef struct { uint32_t tid[3], ntid[3], ctaid[3], nctaid[3]; } Thread;
static inline uint64_t clock_now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ull + t.tv_nsec;
}
#define CAST(to, from, x) ({ from f_ = (x); to t_ = 0; memcpy(&t_, &f_, sizeof t_ < sizeof f_ ? sizeof t_ : sizeof f_); t_; })
#define LOAD(type, at) ({ type v_; memcpy(&v_, (const void *)(at), sizeof v_); v_; })
#define STORE(type, at, x) do { type v_ = (x); memcpy((void *)(at), &v_, sizeof v_); } while (0)
"""


def fail(what):
    sys.exit(f"ptx2c: not supported: {what}")


class Kernel:
    def __init__(self, name, params, body):
        self.name, self.registers, self.offsets = name, {}, {}
        self.shared, self.shared_size, self.barriers = {}, 0, 0
        self.params, end = [], 0
        for text in filter(None, (p.strip() for p in params.split(","))):
            m = re.fullmatch(r"\.param\s+\.(\w+)\s+(?:\.ptr\s+(?:\.\w+\s+)?(?:\.align\s+\d+\s+)?)?(\S+)", text)
            if not m or m[1] not in SIZE:
                fail(text)
            size = SIZE[m[1]]
            offset = (end + size - 1) // size * size
            end = offset + size
            self.params.append((offset, size))
            self.offsets[m[2]] = offset
        self.size = end
        lines = [self.statement(s) for s in self.split(body)]
        # The register declarations stand in the body, so they are known only now.
        names = [(C_TYPE[t], [p] if n is None else [f"{p}{i}" for i in range(n)]) for p, (t, n) in self.registers.items()]
        declared = [f"    {t} {', '.join(f'{x} = 0' for x in xs)};" for t, xs in names if xs]
        # At a barrier the registers are saved and the function returns, so that the other threads of the
        # block can catch up. The next call goes on behind the barrier.
        fields = " ".join(f"{t} {', '.join(xs)};" for t, xs in names if xs)
        every = [x for _, xs in names for x in xs]
        head, tail = [], ["    return 0;", "}"]
        if self.barriers:
            head = [f"    typedef struct {{ {fields} }} State; State *S = state;",
                    f"    if (phase) {{ {' '.join(f'{x} = S->{x};' for x in every)} }}",
                    f"    switch (phase) {{ {' '.join(f'case {i}: goto barrier_{i};' for i in range(1, self.barriers + 1))} }}"]
            save = " ".join(f"S->{x} = {x};" for x in every)
            lines = [line and line.replace("SAVE_REGISTERS", save) for line in lines]
        self.state = f"sizeof(struct {{ {fields} }})" if self.barriers else "0"
        self.code = "\n".join([
            f"static int run_{name}(const uint8_t *P, const Thread *T, uint8_t *shared, void *state, int phase) {{",
            "    (void)P, (void)T, (void)shared, (void)state, (void)phase;", *declared, *head, *filter(None, lines), *tail])

    @staticmethod
    def split(body):
        body = re.sub(r"(?m)^(\s*)(\$?\w+):", r"\1:\2;", body)  # a label becomes a statement of its own
        return filter(None, (s.strip() for s in body.split(";")))

    def register_class(self, name):
        name = name[1:]
        found = self.registers.get(name) or self.registers.get(name.rstrip("0123456789"))
        return found[0] if found else fail(name)

    def get(self, operand, kind):
        """The operand as a C expression of the given type."""
        negated = operand.startswith("!")
        operand = operand.lstrip("!")
        want = C_TYPE[kind]
        if operand in SPECIAL:
            return f"({want}){SPECIAL[operand]}"
        if operand.startswith("%"):
            have = C_TYPE[self.register_class(operand)]
            plain = operand[1:]
            if negated:
                return f"!{plain}"
            both_whole = not {"float", "double"} & {want, have}
            return f"({want}){plain}" if both_whole or want == have else f"CAST({want}, {have}, {plain})"
        if m := re.fullmatch(r"(\w+)\[(\d+)\]", operand):
            return f"({want})(shared + {self.shared[m[1]] + int(m[2])})"
        if re.fullmatch(r"-?\d+U", operand):
            operand = operand[:-1]
        if m := re.fullmatch(r"0[fF]([0-9A-Fa-f]{8})", operand):
            return f"CAST({want}, uint32_t, 0x{m[1]}u)"
        if m := re.fullmatch(r"0[dD]([0-9A-Fa-f]{16})", operand):
            return f"CAST({want}, uint64_t, 0x{m[1]}ull)"
        if re.fullmatch(r"-?\d+|0x[0-9A-Fa-f]+U?", operand):
            return f"({want}){operand}{'ll' if operand[0] == '-' or operand.isdigit() and len(operand) < 19 else 'ull'}"
        return fail(operand)

    def put(self, register, kind, value):
        have, want = C_TYPE[self.register_class(register)], C_TYPE[kind]
        if {"float", "double"} & {have, want} and have != want:
            value = f"CAST({have}, {want}, {value})"
        return f"{register[1:]} = {value};"

    def address(self, operand):
        m = re.fullmatch(r"\[([^+\]]+)(?:\+(-?\d+))?\]", operand)
        if not m:
            fail(operand)
        if m[1] in self.offsets:
            return f"(P + {self.offsets[m[1]] + int(m[2] or 0)})"
        return f"({self.get(m[1], 'u64')} + ({m[2] or 0}))"

    def statement(self, text):
        if text.startswith(".pragma"):
            return ""
        if text.startswith(":"):
            return f"{text[1:].lstrip('$')}:;"
        if m := re.fullmatch(r"\.reg\s+\.(\w+)\s+%(\w+?)(?:<(\d+)>)?", text):
            self.registers[m[2]] = (m[1], m[3] and int(m[3]))
            return ""
        if m := re.fullmatch(r"\.shared\s+\.align\s+(\d+)\s+\.b8\s+(\w+)\[(\d+)\]", text):
            align = int(m[1])
            self.shared[m[2]] = (self.shared_size + align - 1) // align * align
            self.shared_size = self.shared[m[2]] + int(m[3])
            return ""
        guard = ""
        if m := re.match(r"@(!?)%(\w+)\s+", text):
            guard, text = f"if ({m[1]}{m[2]}) ", text[m.end():]
        opcode, *rest = text.split(None, 1)
        name, *mods = opcode.split(".")
        # The registers of a vector stay together: {a, b}, [address]
        ops = [o.strip() for o in re.findall(r"\{[^}]*\}|[^,{]+", "".join(rest)) if o.strip()]
        return f"    {guard}{{ {self.instruction(name, mods, ops, text)} }}"

    def instruction(self, name, mods, ops, text):
        kind = mods[-1] if mods else ""
        if name == "ret":
            return "return 0;"
        if name == "bar" and mods == ["sync"] and ops == ["0"]:
            self.barriers += 1
            return f"SAVE_REGISTERS return {self.barriers}; barrier_{self.barriers}:;"
        if name in ("ld", "st") and len(mods) == 3 and mods[0] in ("global", "shared") and mods[1] in ("v2", "v4"):
            vector, place = ops if name == "ld" else ops[::-1]
            at, out = self.address(place), []
            for i, register in enumerate(vector.strip("{}").split(",")):
                spot = f"({at} + {i * SIZE[kind]})"
                out.append(self.put(register.strip(), kind, f"LOAD({C_TYPE[kind]}, {spot})") if name == "ld" else
                           f"STORE({C_TYPE[kind]}, {spot}, {self.get(register.strip(), kind)});")
            return " ".join(out)
        if name == "bra":
            return f"goto {ops[0].lstrip('$')};"
        if name == "ld" and mods[0] in ("param", "global", "shared", kind):
            return self.put(ops[0], kind, f"LOAD({C_TYPE[kind]}, {self.address(ops[1])})")
        if name == "st" and mods[0] in ("global", "shared", kind):
            return f"STORE({C_TYPE[kind]}, {self.address(ops[0])}, {self.get(ops[1], kind)});"
        if name == "cvta":
            return self.put(ops[0], kind, self.get(ops[1], kind))
        if name == "setp" and len(mods) == 2:
            compare = mods[0]
            a, b = (self.get(o, kind) for o in ops[1:])
            if compare in COMPARE:  # C's != is true for NaN, but PTX's `ne` is not.
                extra = f" && {a} == {a} && {b} == {b}" if compare == "ne" and kind[0] == "f" else ""
                return f"{ops[0][1:]} = {a} {COMPARE[compare]} {b}{extra};"
            if compare[-1] == "u" and compare[:-1] in COMPARE and kind[0] == "f":
                return f"{ops[0][1:]} = {a} != {a} || {b} != {b} || {a} {COMPARE[compare[:-1]]} {b};"
        if name == "selp":
            return self.put(ops[0], kind, f"{ops[3][1:]} ? {self.get(ops[1], kind)} : {self.get(ops[2], kind)}")
        if name == "cvt":
            to, source = mods[-2:]
            how, value = mods[:-2], self.get(ops[1], source)
            if how == ["rzi"] and to[0] in "su" and source[0] == "f":
                return self.put(ops[0], to, f"({C_TYPE[to]}){value}")
            if how == ["rn"] and to[0] == "f" or not how and "f" not in to[0] + source[0]:
                return self.put(ops[0], to, f"({C_TYPE[to]}){value}")
        if kind not in C_TYPE:
            fail(text)
        ctype, args = C_TYPE[kind], [self.get(o, kind) for o in ops[1:]]
        how = mods[:-1]
        if name == "mov" and not how:
            return self.put(ops[0], kind, args[0])
        if kind == "f32" and how == ["approx"]:
            made = {"rcp": "1 / {0}", "sqrt": "sqrtf({0})", "ex2": "exp2f({0})", "lg2": "log2f({0})"}
            if name in made:
                return self.put(ops[0], kind, made[name].format(*args))
        if kind[0] == "f" and name in ("max", "min") and not how:
            return self.put(ops[0], kind, f"f{name}{'f' if kind == 'f32' else ''}({args[0]}, {args[1]})")
        if kind == "pred" and name in ("and", "or", "xor") and not how:
            return self.put(ops[0], kind, f"{args[0]} {BINARY[name]} {args[1]}")
        if kind[0] == "f" and (how == ["rn"] or not how and name in ("add", "sub", "mul")):
            suffix = "f" if kind == "f32" else ""
            made = {"add": "{0} + {1}", "sub": "{0} - {1}", "mul": "{0} * {1}", "div": "{0} / {1}",
                    "rcp": "1 / {0}", "sqrt": "sqrt" + suffix + "({0})", "fma": "fma" + suffix + "({0}, {1}, {2})"}
            if name in made:
                return self.put(ops[0], kind, made[name].format(*args))
        if kind[0] in "bus":
            unsigned = C_TYPE[kind.replace("s", "u")]
            if name in ("add", "sub") and not how:
                return self.put(ops[0], kind, f"({ctype})(({unsigned}){args[0]} {BINARY[name]} ({unsigned}){args[1]})")
            if name in ("and", "or", "xor", "div", "rem") and not how:
                return self.put(ops[0], kind, f"{args[0]} {BINARY[name]} {args[1]}")
            if name in ("max", "min") and not how:
                order = ">" if name == "max" else "<"
                return self.put(ops[0], kind, f"{args[0]} {order} {args[1]} ? {args[0]} : {args[1]}")
            if name in ("shl", "shr") and not how:
                by, bits = self.get(ops[2], "u32"), SIZE[kind] * 8
                over = f"{args[0]} < 0 ? -1 : 0" if name == "shr" and kind[0] == "s" else "0"
                sign = "<<" if name == "shl" else ">>"
                return self.put(ops[0], kind, f"{by} >= {bits} ? ({over}) : ({ctype})({args[0]} {sign} {by})")
            if name in ("mul", "mad"):
                plus = f" + ({unsigned}){args[2]}" if name == "mad" else ""
                if how == ["lo"]:
                    return self.put(ops[0], kind, f"({ctype})(({unsigned}){args[0]} * ({unsigned}){args[1]}{plus})")
                if how == ["hi"] and kind in WIDE and not plus:
                    big = C_TYPE[WIDE[kind]]
                    return self.put(ops[0], kind, f"({ctype})((({big}){args[0]} * {args[1]}) >> {SIZE[kind] * 8})")
                if how == ["wide"] and kind in WIDE and not plus:
                    return self.put(ops[0], WIDE[kind], f"({C_TYPE[WIDE[kind]]}){args[0]} * {args[1]}")
        return fail(text)


def translate(ptx):
    ptx = re.sub(r"/\*.*?\*/", " ", ptx, flags=re.S)
    ptx = re.sub(r"//[^\n]*", "", ptx)
    out, table = [PRELUDE], []
    entries = re.findall(r"\.entry\s+(\w+)\s*(?:\(([^)]*)\))?\s*\{(.*?)\n\}", ptx, flags=re.S)
    for name, params, body in entries:
        k = Kernel(name, params, body)
        out.append(k.code)
        sizes = ", ".join(f"{{{o}, {s}}}" for o, s in k.params)
        out.append(f"static const uint32_t params_{name}[][2] = {{{sizes or '{0, 0}'}}};")
        table.append(f'    {{"{name}", run_{name}, {k.size}, {len(k.params)}, params_{name}, '
                     f"{k.shared_size}, {k.state}}},")
    out.append("const struct { const char *name; int (*run)(const uint8_t *, const Thread *, uint8_t *, void *, int); "
               "uint32_t size, count; const uint32_t (*params)[2]; uint32_t shared, state; } standin_kernels[] = {\n" + "\n".join(table) + "\n    {0}};")
    return "\n".join(out)


if __name__ == "__main__":
    print(translate(sys.stdin.read()))
