// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __mytype_h__
#define __mytype_h__

#include "platform.h"

typedef unsigned long long int uint64_mt;

#ifndef ssize_t
// typedef long long int ssize_t;
#endif

#ifndef uint
        typedef unsigned int uint;
#endif

// offset into a per-position device buffer: 64-bit so that a portion is bounded by memory, not by int
typedef long long int gtoff_t;

#endif// __mytype_h__
