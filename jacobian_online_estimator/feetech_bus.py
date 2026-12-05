# Copyright 2026 Abdullah Aljizani
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.


"""
Small driver for Feetech STS servos (like the STS3215) on one serial bus.

It only does what the joint interface needs: read or write one register on
one servo, and sync read or sync write the same register on several servos
with one packet. It talks to the servos directly through pyserial, so it
runs on the same system Python that ROS 2 uses and doesn't need LeRobot.

Packet format (Feetech protocol 1, words are little endian on STS servos):

    0xFF 0xFF id length instruction params... checksum

length is the number of params plus 2. checksum is the low byte of the
bitwise NOT of the sum of every byte from id to the last param. A servo
answers with the same layout, except the instruction byte is replaced by
an error byte.
"""

import serial

BROADCAST_ID = 0xFE

PING = 0x01
READ = 0x02
WRITE = 0x03
SYNC_READ = 0x82
SYNC_WRITE = 0x83

# STS3215 registers: name -> (address, size in bytes, sign bit or None).
# These match the register table LeRobot uses (rustypot's sts3215 definition).
# Some registers store negative numbers as sign and magnitude: the sign bit
# is set and the rest of the bits hold the size of the number.
REGISTERS = {
    'Model_Number': (3, 2, None),
    'ID': (5, 1, None),
    'Min_Position_Limit': (9, 2, None),
    'Max_Position_Limit': (11, 2, None),
    'CW_Dead_Zone': (26, 1, None),
    'CCW_Dead_Zone': (27, 1, None),
    'Homing_Offset': (31, 2, 11),
    'Torque_Enable': (40, 1, None),
    'Goal_Position': (42, 2, 15),
    'Lock': (55, 1, None),
    'Present_Position': (56, 2, 15),
    'Present_Load': (60, 2, 10),
    'Present_Voltage': (62, 1, None),
    'Present_Temperature': (63, 1, None),
}


class BusError(Exception):
    """A servo didn't answer, or its answer was broken."""


def checksum(body):
    """Return the Feetech checksum of the bytes from id to the last param."""
    return (~sum(body)) & 0xFF


def make_packet(servo_id, instruction, params=b''):
    """Build one instruction packet."""
    body = bytes([servo_id, len(params) + 2, instruction]) + bytes(params)
    return b'\xff\xff' + body + bytes([checksum(body)])


def encode(value, size, sign_bit=None):
    """Turn a number into register bytes, using sign and magnitude if needed."""
    if value < 0:
        if sign_bit is None:
            raise ValueError(f'{value} is negative but this register has no sign bit')
        if -value >= 1 << sign_bit:
            raise ValueError(f'{value} is too big for sign bit {sign_bit}')
        value = -value | (1 << sign_bit)
    elif sign_bit is not None and value >= 1 << sign_bit:
        raise ValueError(f'{value} is too big for sign bit {sign_bit}')
    if value >= 1 << (8 * size):
        raise ValueError(f'{value} does not fit in {size} bytes')
    return value.to_bytes(size, 'little')


def decode(data, sign_bit=None):
    """Turn register bytes back into a number."""
    value = int.from_bytes(data, 'little')
    if sign_bit is not None and value & (1 << sign_bit):
        value = -(value & ((1 << sign_bit) - 1))
    return value


class FeetechBus:
    """
    One serial bus of Feetech servos.

    port is anything with write(), read(n) and reset_input_buffer(), so a
    fake port can be used in tests. Use open_bus() for the real one.
    """

    def __init__(self, port):
        self.port = port
        # error byte from the last answer of each servo. 0 means no error.
        # bits: 0 voltage, 1 sensor, 2 temperature, 3 current, 5 overload
        self.last_error = {}

    def close(self):
        self.port.close()

    def ping(self, servo_id):
        """Return True if the servo answers."""
        self._send(make_packet(servo_id, PING))
        try:
            self._read_status(servo_id, 0)
        except BusError:
            return False
        return True

    def read(self, servo_id, name):
        """Read one register from one servo."""
        addr, size, sign_bit = REGISTERS[name]
        self._send(make_packet(servo_id, READ, bytes([addr, size])))
        return decode(self._read_status(servo_id, size), sign_bit)

    def write(self, servo_id, name, value):
        """Write one register on one servo and wait for its answer."""
        addr, size, sign_bit = REGISTERS[name]
        self._send(make_packet(servo_id, WRITE, bytes([addr]) + encode(value, size, sign_bit)))
        self._read_status(servo_id, 0)

    def sync_read(self, name, ids):
        """
        Read the same register from several servos. Returns {id: value}.

        Every servo answers in the order of ids. If any one of them doesn't
        answer, the whole read fails, so a missing servo never shows up as
        an old or made up value.
        """
        addr, size, sign_bit = REGISTERS[name]
        self._send(make_packet(BROADCAST_ID, SYNC_READ, bytes([addr, size]) + bytes(ids)))
        return {i: decode(self._read_status(i, size), sign_bit) for i in ids}

    def sync_write(self, name, values):
        """
        Write the same register on several servos. values is {id: value}.

        Servos don't answer a sync write, so there is nothing to wait for.
        """
        addr, size, sign_bit = REGISTERS[name]
        params = bytearray([addr, size])
        for i, value in values.items():
            params += bytes([i]) + encode(value, size, sign_bit)
        self._send(make_packet(BROADCAST_ID, SYNC_WRITE, params))

    def _send(self, packet):
        # drop anything left over from an earlier answer so it can't be read as this one
        self.port.reset_input_buffer()
        self.port.write(packet)

    def _read_exact(self, n):
        data = self.port.read(n)
        if len(data) != n:
            raise BusError(f'timed out, got {len(data)} of {n} bytes')
        return data

    def _read_status(self, servo_id, n_params):
        # find the 0xFF 0xFF header. skip up to 32 bytes of noise before giving up
        seen = 0
        for _ in range(32):
            byte = self._read_exact(1)[0]
            seen = seen + 1 if byte == 0xFF else 0
            if seen >= 2:
                break
        else:
            raise BusError(f'no answer header from servo {servo_id}')
        rest = self._read_exact(2)
        while rest[0] == 0xFF:  # more than two 0xFF in a row, keep sliding
            rest = rest[1:] + self._read_exact(1)
        got_id, length = rest
        if got_id != servo_id:
            raise BusError(f'expected an answer from servo {servo_id}, got servo {got_id}')
        if length != n_params + 2:
            raise BusError(f'servo {servo_id} sent length {length}, expected {n_params + 2}')
        tail = self._read_exact(length)
        error, params, check = tail[0], tail[1:-1], tail[-1]
        if checksum(bytes([got_id, length, error]) + params) != check:
            raise BusError(f'bad checksum from servo {servo_id}')
        self.last_error[servo_id] = error
        return params


def open_bus(port_name, baudrate=1_000_000, timeout=0.02):
    """Open the real serial port. timeout is in seconds for each read."""
    return FeetechBus(serial.Serial(port_name, baudrate=baudrate, timeout=timeout))
