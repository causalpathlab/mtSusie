#include <ctime>
#include <string>
#include <Rcpp.h>

#ifndef UTIL_HH_
#define UTIL_HH_

std::string curr_time();

#define TLOG(msg)                                                      \
    {                                                                  \
        Rcpp::Rcerr << "[" << curr_time() << "] " << msg << std::endl; \
    }

#define ELOG(msg)                                                              \
    {                                                                          \
        Rcpp::Rcerr << "[" << curr_time() << "] [Error] " << msg << std::endl; \
    }

#define WLOG(msg)                                                  \
    {                                                              \
        Rcpp::Rcerr << "[" << curr_time() << "] [Warning] " << msg \
                    << std::endl;                                  \
    }

// log the message and return an empty list from an Rcpp entry point
#define ASSERT_RETL(cond, msg)           \
    {                                    \
        if (!(cond)) {                   \
            ELOG(msg);                   \
            return Rcpp::List::create(); \
        }                                \
    }

#endif
