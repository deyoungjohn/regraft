// Puts the PTX text in the program, with the zero byte that cuModuleLoadData needs.
    .section .rodata
    .global kernels_ptx
kernels_ptx:
    .incbin PTX_FILE
    .byte 0
    .section .note.GNU-stack, "", %progbits
