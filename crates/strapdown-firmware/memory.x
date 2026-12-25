/* Arm MPS2 AN500 (Cortex-M7), as `qemu-system-arm -machine mps2-an500` emulates it: code in the 4 MB at 0, and data in
   the 4 MB at 0x2000_0000. */
MEMORY
{
  FLASH : ORIGIN = 0x00000000, LENGTH = 4M
  RAM   : ORIGIN = 0x20000000, LENGTH = 4M
}
