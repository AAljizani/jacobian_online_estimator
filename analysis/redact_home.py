#!/usr/bin/env python3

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

# Clean copies of raw files that have the home folder in them, so they can go in the public
# repo. Some Dec 5 files were saved before trial_logger_node.py started writing the home
# folder as ~, and raw data is never edited, so the raw files stay local and this writes
# copies with the home folder written as ~ instead.
#
#   /usr/bin/python3 analysis/redact_home.py
#
# Finds every file under data/raw with the home folder in it and writes the copy to
# data/derived/redacted/ under the same path it has under data/raw. Nothing else in the file
# is changed. Also writes data/derived/redacted/index.yaml with the sha256 of each raw file
# and of its copy, so the copy can be matched to the raw file it came from.
import hashlib
import os

import yaml

RAW = os.path.join('data', 'raw')
OUT = os.path.join('data', 'derived', 'redacted')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def redact(text, home):
    return text.replace(home + os.sep, '~' + os.sep)


def main():
    home = os.path.expanduser('~')
    entries = []
    for root, _dirs, files in os.walk(RAW):
        for name in sorted(files):
            path = os.path.join(root, name)
            with open(path, 'rb') as f:
                data = f.read()
            if home.encode() not in data:
                continue
            clean = redact(data.decode(), home)
            if home in clean:
                raise SystemExit(f'home folder still in {path} after the replace')
            rel = os.path.relpath(path, RAW)
            out = os.path.join(OUT, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, 'w') as f:
                f.write(clean)
            entries.append({'raw': path, 'raw_sha256': sha256(data),
                            'copy': out, 'copy_sha256': sha256(clean.encode())})
            print(out)
    entries.sort(key=lambda e: e['raw'])
    with open(os.path.join(OUT, 'index.yaml'), 'w') as f:
        yaml.safe_dump({'script': 'analysis/redact_home.py',
                        'note': 'raw files kept local because they had the home folder in them',
                        'files': entries}, f, sort_keys=False)
    print(f'{len(entries)} files')


if __name__ == '__main__':
    main()
