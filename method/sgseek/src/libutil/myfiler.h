// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __myfiler_h__
#define __myfiler_h__

#include <stdio.h>
#include <string>

#include <sys/types.h>
#include <sys/stat.h>
#include "platform.h"

// file/directory routines
bool file_exists( const char*,
    mode_t mode = S_IFREG
);
inline
bool directory_exists( const char* pathname ) {
    return file_exists( pathname,
    S_IFDIR
    );
}
int mymkdir(const char* pathname);

#endif// __myfiler_h__
