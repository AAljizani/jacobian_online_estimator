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


"""Tests for the Feetech driver, using a fake bus that acts like real servos."""

from jacobian_online_estimator.feetech_bus import BusError
from jacobian_online_estimator.feetech_bus import checksum
from jacobian_online_estimator.feetech_bus import decode
from jacobian_online_estimator.feetech_bus import encode
from jacobian_online_estimator.feetech_bus import FeetechBus
from jacobian_online_estimator.feetech_bus import make_packet
import pytest


class FakeServos:
    """Pretends to be a serial port with servos on it. Each servo has 256 bytes of registers."""

    def __init__(self, ids, noise=b''):
        self.mem = {i: bytearray(256) for i in ids}
        self.rx = bytearray()
        self.noise = noise  # bytes put in front of every answer
        self.corrupt = False
        self.packets = []

    def reset_input_buffer(self):
        self.rx.clear()

    def write(self, data):
        self.packets.append(bytes(data))
        assert data[:2] == b'\xff\xff'
        servo_id, length, instr = data[2], data[3], data[4]
        params = data[5:5 + length - 2]
        assert checksum(data[2:-1]) == data[-1]
        if instr == 0x01:
            self._answer(servo_id, b'')
        elif instr == 0x02:
            addr, size = params
            self._answer(servo_id, self.mem.get(servo_id, b'')[addr:addr + size])
        elif instr == 0x03:
            if servo_id in self.mem:
                self.mem[servo_id][params[0]:params[0] + len(params) - 1] = params[1:]
            self._answer(servo_id, b'')
        elif instr == 0x82:
            addr, size = params[0], params[1]
            for i in params[2:]:
                self._answer(i, self.mem.get(i, b'')[addr:addr + size])
        elif instr == 0x83:
            addr, size = params[0], params[1]
            body = params[2:]
            for k in range(0, len(body), size + 1):
                i = body[k]
                if i in self.mem:
                    self.mem[i][addr:addr + size] = body[k + 1:k + 1 + size]
        return len(data)

    def _answer(self, servo_id, params):
        if servo_id not in self.mem:
            return  # a missing servo says nothing
        body = bytes([servo_id, len(params) + 2, 0]) + bytes(params)
        check = checksum(body) ^ (0xFF if self.corrupt else 0)
        self.rx += self.noise + b'\xff\xff' + body + bytes([check])

    def read(self, n):
        out = bytes(self.rx[:n])
        del self.rx[:n]
        return out

    def close(self):
        pass


def test_packets_match_known_bytes():
    assert make_packet(1, 0x01) == bytes.fromhex('ffff010201fb')
    # read 2 bytes of Present_Position (address 56) from servo 1
    assert make_packet(1, 0x02, bytes([56, 2])) == bytes.fromhex('ffff0104023802be')


def test_sign_magnitude():
    assert decode(b'\x05\x80', 15) == -5
    assert encode(-5, 2, 15) == b'\x05\x80'
    assert decode(encode(2047, 2, 11), 11) == 2047
    assert encode(-2047, 2, 11) == b'\xff\x0f'
    assert decode(encode(3000, 2, 15), 15) == 3000
    with pytest.raises(ValueError):
        encode(2048, 2, 11)
    with pytest.raises(ValueError):
        encode(-1, 1)
    with pytest.raises(ValueError):
        encode(256, 1)


def test_read_and_write_one_servo():
    port = FakeServos([1, 2])
    bus = FeetechBus(port)
    bus.write(2, 'Goal_Position', 2100)
    assert port.mem[2][42:44] == (2100).to_bytes(2, 'little')
    port.mem[2][56:58] = encode(2093, 2, 15)
    assert bus.read(2, 'Present_Position') == 2093
    assert bus.ping(1)
    assert not bus.ping(9)


def test_sync_read_and_write():
    ids = [1, 2, 3, 4, 5, 6]
    port = FakeServos(ids)
    bus = FeetechBus(port)
    bus.sync_write('Goal_Position', {i: 2000 + i for i in ids})
    for i in ids:
        port.mem[i][56:58] = port.mem[i][42:44]
        port.mem[i][63] = 30 + i
    assert bus.sync_read('Present_Position', ids) == {i: 2000 + i for i in ids}
    assert bus.sync_read('Present_Temperature', ids) == {i: 30 + i for i in ids}


def test_negative_homing_offset_reads_back():
    port = FakeServos([1])
    port.mem[1][31:33] = encode(-137, 2, 11)
    assert FeetechBus(port).sync_read('Homing_Offset', [1]) == {1: -137}


def test_missing_servo_fails_the_whole_read():
    bus = FeetechBus(FakeServos([1, 2, 3]))
    with pytest.raises(BusError):
        bus.sync_read('Present_Position', [1, 2, 3, 4])


def test_bad_checksum_is_caught():
    port = FakeServos([1])
    port.corrupt = True
    with pytest.raises(BusError):
        FeetechBus(port).read(1, 'Present_Position')


def test_noise_before_an_answer_is_skipped():
    port = FakeServos([1], noise=b'\x00\x13\xff')
    port.mem[1][56:58] = encode(1234, 2, 15)
    assert FeetechBus(port).read(1, 'Present_Position') == 1234
