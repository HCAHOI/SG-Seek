// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __macros_h__
#define __macros_h__

#define ALIGN_DOWN( offset, alignment ) \
    ( (offset) & ~((alignment) - 1) )

#define ALIGN_UP( offset, alignment ) \
    ( ((offset) + (alignment) - 1) & ~((alignment) - 1) )

#define PCMIN( a, b )   (( a ) < ( b ) ? ( a ) : ( b ))
#define PCMAX( a, b )   (( a ) > ( b ) ? ( a ) : ( b ))
#define TIMES2( arg )   (( arg )+( arg ))
#define SQRD( arg )     (( arg )*( arg ))


#endif// __macros_h__
