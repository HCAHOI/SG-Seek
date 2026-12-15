// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#include <stdio.h>
#include <stdarg.h>
#include <time.h>

#include <string>
#include <thread>
#include <chrono>

#include "platform.h"
#include "mytype.h"
#include "myexception.h"
#include "mylimits.h"
#include "msg.h"

// the program's start, or a session's call's (sgseek.cpp): what the log's times and the ledger's since-program-start
// count from
std::chrono::high_resolution_clock::time_point gtSTART =
std::chrono::high_resolution_clock::now();

const char* PROGNAME = NULL;

int         VERBOSE = 0;
bool        WARNINGSRECORDED = false;
bool        ERRORSRECORDED = false;

// set global variables
void SetProgramName( const char* name )
{
    PROGNAME = my_basename( name );
}

void SetVerboseMode( int value )
{
    VERBOSE = value;
}

// messaging routines
void error( const char* str, bool putnl )
{
    ERRORSRECORDED = true;
    if(str && PROGNAME && putnl)
        fprintf( stderr, "[%s] ERROR: %s%s%s", PROGNAME, str, NL, NL);
    else if(str && PROGNAME)
        fprintf( stderr, "[%s] ERROR: %s%s", PROGNAME, str, NL);
    else if(str && putnl)
        fprintf( stderr, "ERROR: %s%s%s", str, NL, NL);
    else if(str)
        fprintf( stderr, "ERROR: %s%s", str, NL);
}

void warning( const char* str, bool putnl, int/* minlevel */)
{
// if( VERBOSE < minlevel ) return;
    WARNINGSRECORDED = true;
    if(str && PROGNAME && putnl)
        fprintf( stderr, "[%s] WARNING: %s%s%s", PROGNAME, str, NL, NL);
    else if(str && PROGNAME)
        fprintf( stderr, "[%s] WARNING: %s%s", PROGNAME, str, NL);
    else if(str && putnl)
        fprintf( stderr, "WARNING: %s%s%s", str, NL, NL);
    else if(str)
        fprintf( stderr, "WARNING: %s%s", str, NL);
}

void checkforwarnings()
{
    if( !WARNINGSRECORDED && !ERRORSRECORDED)
        return;
    if(PROGNAME)
        fprintf( stderr, "%s[%s] There are %s.%s", NL, PROGNAME,
                ERRORSRECORDED? "ERRORS": "WARNINGS", NL);
    else
        fprintf( stderr, "%sThere are %s.%s", NL,
                ERRORSRECORDED? "ERRORS": "WARNINGS", NL);
}

void message( const char* str, bool putnl, int minlevel )
{
    if( VERBOSE < minlevel )
        return;

    std::chrono::high_resolution_clock::time_point tnow =
    std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> elpsd = tnow - gtSTART;

    if(str && PROGNAME && putnl)
        fprintf( stderr, "[%s] {%.6fs} (%zu) %s%s%s", PROGNAME, elpsd.count(),
                std::hash<std::thread::id>{}(std::this_thread::get_id()),
                str, NL, NL);
    else if(str && PROGNAME)
        fprintf( stderr, "[%s] {%.6fs} (%zu) %s%s", PROGNAME, elpsd.count(),
                std::hash<std::thread::id>{}(std::this_thread::get_id()),
                str, NL);
    else if(str && putnl)
        fprintf( stderr, "{%.6fs} (%zu) %s%s%s", elpsd.count(),
                std::hash<std::thread::id>{}(std::this_thread::get_id()),
                str, NL, NL);
    else if(str)
        fprintf( stderr, "{%.6fs} (%zu) %s%s", elpsd.count(),
                std::hash<std::thread::id>{}(std::this_thread::get_id()),
                str, NL);
}


// print_dtime: print date and local time
void print_dtime(int minlevel)
{
    if( VERBOSE < minlevel )
        return;
    char tmstr[BUF_MAX];
    time_t t = time(NULL);
    struct tm* ctm = localtime(&t);
    if( ctm ) {
        if( strftime(tmstr, sizeof(tmstr), "%c", ctm) != 0) {
            if(PROGNAME)
                fprintf(stderr,"[%s] %s%s%s", PROGNAME, tmstr,NL,NL);
            else
                fprintf(stderr,"%s%s%s", tmstr,NL,NL);
        }
    }
}

// path-processing functions
const char* my_basename( const char* name )
{
    const char* bp = NULL;
    if( name )
        for(bp  = name + strlen( name );
            bp != name && bp[-1] != DIRSEP;
            bp-- );
    return  bp;
}
