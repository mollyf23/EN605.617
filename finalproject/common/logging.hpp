///============================================================================
//	Johns Hopkins University Engineering Programs for Professionals
//	605.667 Computer Graphics and 605.767 Applied Computer Graphics
//	Instructor:	Brian Russin
//
//	Author:  Brian Russin
//	File:    logging.hpp
//	Purpose: Write messages to a log file
//============================================================================

#ifndef __COMMON_LOGGING_HPP__
#define __COMMON_LOGGING_HPP__

#include <cstdint>
#include <format>
#include <fstream>
#include <iostream>
#include <string>

namespace cg
{

void init_logging(const std::string &filename);

class Log
{
  public:
    Log(const Log &) = delete;
    Log &operator=(const Log &) = delete;

    static Log               &get_instance();
    static const std::string &get_filename();

    static std::ofstream &out_stream();

    void set_filename(const std::string &filename);

  private:
    std::string   filename_;
    std::ofstream ofs_;

    Log();
    ~Log();
    std::ofstream &get_stream();
};

template <typename... Args>
void log_msg(const char *message, Args &&...args)
{
    auto &ofs = Log::out_stream();

    std::string s = std::vformat(std::string(message), std::make_format_args(args...));
    ofs.write(s.c_str(), s.length());
    ofs.put('\n');
}

} // namespace cg

#endif
