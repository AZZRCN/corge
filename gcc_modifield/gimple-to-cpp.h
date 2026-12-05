/* GIMPLE to C++ source emitter.
   Copyright (C) 2021 Free Software Foundation, Inc.

This file is part of GCC.

GCC is free software; you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free
Software Foundation; either version 3, or (at your option) any later
version.

GCC is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
for more details.

You should have received a copy of the GNU General Public License
along with GCC; see the file COPYING3.  If not see
<http://www.gnu.org/licenses/>.  */

#ifndef GCC_GIMPLE_TO_CPP_H
#define GCC_GIMPLE_TO_CPP_H

/* 将所有函数和全局变量以 C++ 源码形式输出到 FILE。
   该函数在 -fo3-pre-expand 开启时，由 symbol_table::compile() 调用，
   在所有 GIMPLE pass（含 O3 独有）完成后，跳过 RTL/backend。
   输出为合法 C++20 源码，可用 -O2 重新编译。  */
extern void gimple_to_cpp_emit_all (FILE *file);

#endif /* GCC_GIMPLE_TO_CPP_H */
