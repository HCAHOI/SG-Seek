// Modified for SG-Seek, 2026.
/***************************************************************************
 *   Copyright (C) 2021-2023 Mindaugas Margelevicius                       *
 *   Institute of Biotechnology, Vilnius University                        *
 ***************************************************************************/

#ifndef __DRDataDeleter_h__
#define __DRDataDeleter_h__

#include "libutil/mybase.h"

#include <memory>


#include "libutil/CLOptions.h"


struct DRDataDeleter {
    void operator()(void* p) const {
        if(p)
            std::free(p);
    };
};

struct DRHostDataDeleter {
    void operator()(void* p) const {
        if(p) {
            // std::free(p);
            my_aligned_free(p);
        }
    };
};


#endif// __DRDataDeleter_h__
