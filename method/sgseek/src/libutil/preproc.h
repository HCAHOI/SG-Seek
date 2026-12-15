// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __preproc_h__
#define __preproc_h__

#define STR( arg )                  #arg
#define TOSTR( arg )                STR( arg )
#define CONCATSTRA( arg1, arg2 )    TOSTR( arg1 ) arg2


#endif// __preproc_h__
