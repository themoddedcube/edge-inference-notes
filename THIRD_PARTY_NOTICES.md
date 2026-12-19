# Third-party notices

`docs/stylesheets/extra.css` is adapted from
[rhuangx/Physical-AI-Inference](https://github.com/rhuangx/Physical-AI-Inference),
used under the MIT License:

    MIT License

    Copyright (c) 2026 Richard Huang

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

`code/pi05_looped_expert.py` uses and partly follows code from
[openpi](https://github.com/Physical-Intelligence/openpi) by Physical Intelligence (commit
15a9616): its `prefix_cache` function adapts the prefix and key-value cache computation in
`PI0Pytorch.sample_actions` (`src/openpi/models_pytorch/pi0_pytorch.py`), changed to run once per
training batch without gradients. openpi is licensed under the Apache License, Version 2.0
(https://www.apache.org/licenses/LICENSE-2.0); see openpi's `LICENSE` file for the full text.
