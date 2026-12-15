// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __localconfig_h__
#define __localconfig_h__

#include "libutil/preproc.h"
#include "libutil/platform.h"

#define CONCATSTRSEP(arg1)      CONCATSTRA(arg1, DIRSEPSTR)

#if !defined(SGSEEKSTATEDIR)
#   error   "Unable to compile: Undefined configuration directory (SGSEEKSTATEDIR)."
#endif

#define VARDIR var
#define PARAM_DIRNAME  SGSEEKSTATEDIR

#define PARAM_FILENAME sgseek.par
#define PARAM_FULLNAME CONCATSTRSEP( PARAM_DIRNAME ) TOSTR( PARAM_FILENAME )

static const char*  var_param_DIR = TOSTR( VARDIR );
static const char*  var_param_DIRNAME = TOSTR( PARAM_DIRNAME );

static const char*  var_param_FILENAME = TOSTR( PARAM_FILENAME );
static const char*  var_param_FULLPATHNAME = PARAM_FULLNAME;


#endif// __localconfig_h__
