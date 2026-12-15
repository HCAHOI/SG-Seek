// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __btckcoords_h__
#define __btckcoords_h__

// invalid DP cell coordinates (positions; as a result of CombineCoords); or Stop marker:

// CombineCoords: combine (x,y) coordinates (structure pairwise positions) into one integer value; NOTE: the arguments x
// and y are supposed to contain 16-bit values!
__host__ __device__ __forceinline__
unsigned int CombineCoords(unsigned int x, unsigned int y)
{
    return (x << 16) | y;// (y & 0xffff);
}

#endif// __btckcoords_h__
