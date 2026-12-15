// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include <sys/types.h>
#include <sys/stat.h>

#include <string.h>
#include <stdlib.h>
#include <errno.h>

#include <string>

#include "platform.h"
#include "mylimits.h"
#include "myfiler.h"

// file_exists: check if file exists; return true if it does
bool file_exists( const char* name,
	mode_t
	mode )
{
    struct stat info;
    bool exists = false;

    if( name ) {
        if( stat( name, &info ) < 0 ) {
            errno = 0;// reset error
            return exists;
        }

        if(( S_IFMT & info.st_mode ) == mode )
            exists = true;
    }

    return exists;
}


// mymkdir: make a directory; returns -1 on error;
int mymkdir(const char* pathname)
{
    // a directory that exists is made: of two threads creating one directory, the loser of exists-then-mkdir would
    // otherwise fail on EEXIST
    if(mkdir(pathname, 0775/* mode */) == 0 || (errno == EEXIST && directory_exists(pathname)))
        return 0;
    return -1;
}
