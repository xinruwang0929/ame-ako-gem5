// Linux SE write(1, buffer, size), independent of the AME kernel.
    .text
    .globl guest_write
    .type guest_write,@function
guest_write:
    mv a2, a1
    mv a1, a0
    li a0, 1
    li a7, 64
    ecall
    ret
    .size guest_write, .-guest_write
    .section .note.GNU-stack,"",@progbits
