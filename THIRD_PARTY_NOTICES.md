# Third-Party Notices & Provenance (`Reify v0.3.2`)

Reify is dual-licensed under `Apache-2.0 OR MIT` (see `COPYRIGHT`, `LICENSE-APACHE`, and `LICENSE-MIT`).
This document lists every third-party software library, vendored header, repository test fixture, and external system/build dependency used by Reify v0.3.2, verified against `PROVENANCE.tsv` and `cmake/ae_third_party.cmake`.

---

## 1. Summary Dependency Matrix (Verified Against `PROVENANCE.tsv`)

### 1.1 Vendored In-Repository Components (Runtime Headers & Repository Test Fixtures)

| Component | Version / Commit | SPDX License | Upstream URL | Link / Distribution Mode | SHA-256 Digest |
|---|---|---|---|---|---|
| **miniaudio** | `0.11.26` (`877ea4a7c2601c7b0f2a44e83dfac42e6470fea6`) | `Unlicense OR MIT-0` | https://github.com/mackron/miniaudio | Vendored single header (`engine/third_party/miniaudio/miniaudio.h`), compiled only into optional `ae_audio_device` | `6b4c7911e2c0f373561dd3748b3d575cd77200a0ba65aaec52d3fc0b78c7087d` *(4 comment-only lines neutralized; upstream: `6b376c7fbb1352ba1e0e432ab66069b335ea9405e45cb6c30b97ef0f3c9c3e0e`)* |
| **stb (`stb_image.h`, `stb_image_write.h`)** | `stb_image v2.34`, `stb_image_write v1.19` | `MIT OR Unlicense` | https://github.com/nothings/stb | Vendored headers (`engine/third_party/stb/`), `stb_image_write.h` installed into SDK headers for `ae_geo` / `ae_rt_gfx` | `stb_image.h`: `dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020`; `stb_image_write.h`: `5d89edc8bffd848f3e138b2a1dbec67aadbed591894bde16ade7c83dc233af9b` |
| **Naver Nanum Gothic (`NanumGothic.ttf`)** | Ubuntu 24.04 `fonts-nanum` | `OFL-1.1` | https://hangeul.naver.com / Debian `fonts-nanum` | **NOT bundled in prebuilt SDK releases** (`engine/assets/fonts/NanumGothic.ttf` is strictly an internal repository test-only fixture; distributed SDKs ship `0` `.ttf` fonts and use `ae::ui::FontAtlas`'s embedded ASCII fallback + user `--font` / `scene_manifest.json`) | `48a28e97b34fc8e5b157657633670cd1b7de126cfc414da65ce9c3d5bc8be733` |

Vendored license files (SHA-256) are `engine/third_party/miniaudio/LICENSE` (`457f1b500e0adf6bc059edddfa78a2f62012e7c3bb43476c20e0bd23b25ba0eb`) and `engine/third_party/stb/LICENSE` (`eb36e45c704dd0b59730115523e089b051852625b4db0a6fe76c991900af20e7`).

### 1.2 Pinned FetchContent Dependencies (Lazily Fetched & Statically Linked via `cmake/ae_third_party.cmake`)

These sources are fetched on demand or supplied by a local cache. Verify prepopulated caches independently. The simdjson and simdutf digests describe the downloaded sources used for the reference configuration. Compatible system packages can take precedence.

| Component | Pinned Version / Commit | SPDX License | Upstream URL | Requiring Module(s) & Link Mode | Pinned Hash / Commit |
|---|---|---|---|---|---|
| **JoltPhysics** | `v5.7.0` | `MIT` | https://github.com/jrouwe/JoltPhysics | `ae_physics` (static `libJolt.a`, `CROSS_PLATFORM_DETERMINISTIC=ON`) | Tarball SHA-256: `9a0a405f2375dc4bd9f72486c56e1cbc7794c6a62e42fc48fadea45dfc93dacc` |
| **RecastNavigation** (`Recast`, `Detour`, `DetourCrowd`) | `9f4ce64458dfae86e1239c525ddc219c4e9e06f1` | `Zlib` | https://github.com/recastnavigation/recastnavigation | `ae_physics` (static `libRecast.a`, `libDetour.a`, `libDetourCrowd.a`) | Git commit `9f4ce64458dfae86e1239c525ddc219c4e9e06f1` |
| **meshoptimizer** | `v1.3-87-g67a14bf4` (`67a14bf4845963b35b67f857234ab3baf62260d9`) | `MIT` | https://github.com/zeux/meshoptimizer | `ae_gfx`, `ae_geo` (single static target `libae_meshopt.a`) | Git commit `67a14bf4845963b35b67f857234ab3baf62260d9` |
| **fastgltf** | `d059308d2c12609486f2d9be9b11a1aa06e15d22` | `MIT` | https://github.com/spnda/fastgltf | `ae_geo`, `ae_verify` (static `ae_fastgltf` / `libfastgltf.a`) | Git commit `d059308d2c12609486f2d9be9b11a1aa06e15d22` |
| **simdjson** *(fetched by fastgltf)* | `5.2.0` | `Apache-2.0 OR MIT` | https://github.com/simdjson/simdjson | Transitive static dependency of `fastgltf` | `simdjson.h`: `93317d8470f0e1f7bbb17a268b400838fd91372822c7b44740be3207b0f58bd5`; `simdjson.cpp`: `44d9c6d24915f8f7f90f33fe1cd87b8f4f3f61533fafc87fa2235d25603593d8` |
| **simdutf** *(fetched by fastgltf CMake)* | `v9.3.3` | `Apache-2.0 OR MIT` | https://github.com/simdutf/simdutf | Transitive static dependency of `fastgltf` (`libfastgltf_simdutf.a`) | `simdutf.h`: `90d39faf26030d18a6caec00b34a09ca4855804e7c2a9d59bf93d5d506347486`; `simdutf.cpp`: `566033aa28edfaaa12aff8dfcfc720bc0dea0af1c0a0462bbd903c4cba1814b7` |
| **xatlas** | `f700c7790aaa030e794b52ba7791a05c085faf0c` | `MIT` | https://github.com/jpcy/xatlas | `ae_geo` (compiles `source/xatlas/xatlas.cpp` ONLY; unused `thirdparty/Eigen` and `libigl` are strictly excluded) | Git commit `f700c7790aaa030e794b52ba7791a05c085faf0c` |
| **SDL3** | `3.4.22` | `Zlib` | https://github.com/libsdl-org/SDL | `ae_platform` (static `SDL3::SDL3-static`; `SDL_GPU=OFF`, `SDL_AUDIO=OFF`, `SDL_RENDER=OFF` — window/input/IME/surface only) | Tarball SHA-256: `60311d7eb782ba4db8dcf29c01c25e04071973a464a31dd96016dcdbe3ec9427` |

### 1.3 External System Libraries, Build Tools & Specification References (Not Bundled)

| Component | SPDX License | Upstream / Provider | Scope (Build-Only vs. Runtime Dynamic Link) |
|---|---|---|---|
| **Vulkan Headers & Loader** | `Apache-2.0` | Khronos Group (`find_package(Vulkan)`) | Runtime dynamic link (`ae_gfx` on Linux, `ae_rt_gfx`, `ae_vfx`) |
| **Khronos glslang (`glslangValidator`)** | `BSD-3-Clause` / `Apache-2.0` | Khronos Group (`find_program(glslangValidator)`) | Build-time only (offline GLSL-to-SPIR-V shader compilation) |
| **Google Shaderc (`libshaderc`)** | `Apache-2.0` | https://github.com/google/shaderc | Runtime dynamic link (`ae_gfx` runtime shader hot-reload & GPU radar on Linux) |
| **libpng** | `libpng-2.0` | OS package manager (`find_package(PNG)`) | Runtime dynamic link (`ae_gfx`, `ae_verify` PNG I/O) |
| **zlib** | `Zlib` | OS package manager (`find_package(ZLIB)`) | Runtime dynamic link (`libpng` and deterministic DEFLATE streams) |
| **OpenSSL Crypto (`libcrypto`)** | `Apache-2.0` | OpenSSL 3.x (`find_package(OpenSSL)`) | Runtime dynamic link (`ae_gfx` SHA-256 digests) |
| **Apple Metal / QuartzCore / Foundation / AppKit / CoreAudio / AudioToolbox** | Apple macOS SDK System ABI | Apple macOS SDK (ARM64) | Runtime OS framework link (`ae_gfx` Metal backend, `ae_audio_device` on macOS) |
| **XXH3-64 Specification** *(algorithm reference only)* | `BSD-2-Clause` (reference spec) | Yann Collet, xxHash 0.8.2 specification | Clean-room C++23 implementation in `engine/modules/core/src/core/hash.cpp` using the published XXH3-64 constants; zero vendored `xxhash.h` files |

> **OS Standard C/C++ Runtime Boundary**: On Linux, compiled binaries dynamically link standard OS runtime libraries (`glibc` under `LGPL-2.1`, `libstdc++` / `libgcc_s` under `GPL-3.0-with-GCC-exception`) supplied by the host operating system loader. Reify contains **zero** statically linked GPL, LGPL, AGPL, or SSPL code.

---

## 2. Distribution boundary

The first-party modules, standalone examples, and optional RT renderer are covered by the root licenses. The dependency inventory covers distributed source, the reference configuration and the associated SDK. The legacy ufbx importer, SPIRV-Cross and slangc build tools, and private game assets are excluded from this distribution. The xatlas target compiles only `source/xatlas/xatlas.cpp`. It does not compile the upstream Eigen or libigl trees. Platform SDKs and system runtimes remain external. Recheck dependencies and runtime linkage when building a binary distribution.

---

## 3. Required Third-Party Copyright & License Notices

### 3.1 JoltPhysics (MIT)
```text
Copyright 2021 Jorrit Rouwe

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### 3.2 RecastNavigation (Zlib)
```text
Copyright (c) 2009 Mikko Mononen memon@inside.org

This software is provided 'as-is', without any express or implied
warranty.  In no event will the authors be held liable for any damages
arising from the use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it
freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not
claim that you wrote the original software. If you use this software
in a product, an acknowledgment in the product documentation would be
appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be
misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
```

### 3.3 Simple DirectMedia Layer — SDL3 (Zlib)
```text
Copyright (C) 1997-2026 Sam Lantinga <slouken@libsdl.org>
  
This software is provided 'as-is', without any express or implied
warranty.  In no event will the authors be held liable for any damages
arising from the use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it
freely, subject to the following restrictions:
  
1. The origin of this software must not be misrepresented; you must not
   claim that you wrote the original software. If you use this software
   in a product, an acknowledgment in the product documentation would be
   appreciated but is not required. 
2. Altered source versions must be plainly marked as such, and must not be
   misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
```

### 3.4 meshoptimizer (MIT)
```text
MIT License

Copyright (c) 2016-2026 Arseny Kapoulkine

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
```

### 3.5 fastgltf (MIT)
```text
The MIT License

Copyright (c) 2022 - 2026 Sean Apeler.
All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

### 3.6 simdjson (Apache-2.0 OR MIT)
```text
Copyright 2018-2025 The simdjson authors

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### 3.7 simdutf (Apache-2.0 OR MIT)
```text
Copyright 2021 The simdutf authors

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### 3.8 xatlas (MIT)
```text
MIT License

Copyright (c) 2018-2020 Jonathan Young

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
```

### 3.9 stb — `stb_image.h` & `stb_image_write.h` (MIT OR Unlicense)
```text
The software libraries in this repository are in the public domain. Most
of them are also available under the MIT license -- choose whichever you prefer.
------------------------------------------------------------------------------
ALTERNATIVE A - MIT License
Copyright (c) 2017 Sean Barrett
Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
------------------------------------------------------------------------------
ALTERNATIVE B - Public Domain (www.unlicense.org)
This is free and unencumbered software released into the public domain.
Anyone is free to copy, modify, publish, use, compile, sell, or distribute this
software, either in source code form or as a compiled binary, for any purpose,
commercial or non-commercial, and by any means.
In jurisdictions that recognize copyright laws, the author or authors of this
software dedicate any and all copyright interest in the software to the public
domain. We make this dedication for the benefit of the public at large and to
the detriment of our heirs and successors. We intend this dedication to be an
overt act of relinquishment in perpetuity of all present and future rights to
this software under copyright law.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### 3.10 miniaudio (Unlicense OR MIT-0)
```text
This software is available as a choice of the following licenses. Choose
whichever you prefer.

===============================================================================
ALTERNATIVE 1 - Public Domain (www.unlicense.org)
===============================================================================
This is free and unencumbered software released into the public domain.

Anyone is free to copy, modify, publish, use, compile, sell, or distribute this
software, either in source code form or as a compiled binary, for any purpose,
commercial or non-commercial, and by any means.

In jurisdictions that recognize copyright laws, the author or authors of this
software dedicate any and all copyright interest in the software to the public
domain. We make this dedication for the benefit of the public at large and to
the detriment of our heirs and successors. We intend this dedication to be an
overt act of relinquishment in perpetuity of all present and future rights to
this software under copyright law.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

For more information, please refer to <http://unlicense.org/>

===============================================================================
ALTERNATIVE 2 - MIT No Attribution
===============================================================================
Copyright 2025 David Reid

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 3.11 Naver Nanum Gothic — `NanumGothic.ttf` (SIL Open Font License 1.1, Repository Test Fixture Only)
**Distribution Note (`v0.3.2`)**: `engine/assets/fonts/NanumGothic.ttf` is **NOT bundled or installed in prebuilt SDK releases** (used strictly as an internal repository test fixture). The repository fixture embeds the following notice in its name table:

Copyright © 2011 NHN Corporation. All rights reserved. Font designed by Sandoll Communications Inc.

```text
Copyright (c) 2010, NHN Corporation (http://www.nhncorp.com),
with Reserved Font Name Nanum, Naver Nanum, NanumGothic, Naver 
NanumGothic, NanumMyeongjo, Naver NanumMyeongjo, NanumBrush, Naver
NanumBrush, NanumPen, Naver NanumPen.

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
http://scripts.sil.org/OFL


-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded, 
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```

### 3.12 Apache-2.0 / System Libraries & Specification Attribution
- **OpenSSL 3.x (`libcrypto`)**, **Vulkan Headers / Loader**, and **Google Shaderc (`libshaderc`)** are licensed under the Apache License, Version 2.0 (see repository root `LICENSE-APACHE`).
- **Khronos glslang (`glslangValidator`)** is used exclusively at build time to compile GLSL into SPIR-V (BSD-3-Clause / Apache-2.0).
- **libpng** (`libpng-2.0`) and **zlib** (`Zlib`) are dynamically linked from the host OS package manager.
- **XXH3-64 Constants**: `engine/modules/core/src/core/hash.cpp` implements the published XXH3-64 algorithm specification (Yann Collet, xxHash 0.8.2, https://github.com/Cyan4973/xxHash, BSD-2-Clause reference specification) in clean-room C++23 with portable AVX2 and ARM64 NEON SIMD paths.
