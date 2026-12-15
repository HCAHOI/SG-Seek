// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __templates_h__
#define __templates_h__

// absolute value of the difference:
template <typename T>
T GetAbsDiff(T v1, T v2) {return (v1 < v2)? v2 - v1: v1 - v2;}

// min/max
template <typename T> T mymax(T a, T b){ return a<b?b:a; }
template <typename T> T mymin(T a, T b){ return a<b?a:b; }


#endif// __templates_h__
