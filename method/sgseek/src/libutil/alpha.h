// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __alpha_h__
#define __alpha_h__

#include "platform.h"


// {{SS states
enum SSSTATES {
    SS_C,
    SS_E,
    SS_H,
    SS_NSTATES
};
extern const char* gSSAlphabet;// {"CEH"}
extern const char* gSSlcAlphabet;// {" eh"}
// }}


#endif// __alpha_h__
