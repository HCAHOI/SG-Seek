// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __mylimits_h__
#define __mylimits_h__

#ifdef UINT_MAX
#   define MYSIZE_MAX UINT_MAX
#else
#   define MYSIZE_MAX 4294967295
#endif

#define ONEM    1048576

#ifndef INT_MAX
#   define INT_MAX 2147483647
#endif

#ifndef UINT_MAX
#   define UINT_MAX 4294967295U
#endif

// default size for a short string
#define BUF_MAX     256
#define KBYTE       1024

// description length saved (>4!!)
#define DEFAULT_DESCRIPTION_LENGTH 128

#endif// __mylimits_h__
