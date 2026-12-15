// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __dputils_h__
#define __dputils_h__

#include "libutil/macros.h"
#include <stddef.h>

// GetMaxTileDiagonalElems
inline
unsigned int GetMaxTileDiagonalElems(
    size_t dbstrlen, size_t querylen, size_t tilewidth, size_t tilelen)
{
    const size_t tilesalongquery = (querylen + tilewidth - 1) / tilewidth;
    const size_t bpw = tilewidth + tilelen;
    size_t maxtilediagelems = ((dbstrlen + bpw) + bpw - 1) / bpw;
    return (unsigned int)PCMIN(tilesalongquery, maxtilediagelems);
}

#endif// __dputils_h__
