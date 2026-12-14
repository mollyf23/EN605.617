#include "common/logging.hpp"

#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <iostream>

namespace cg
{

void init_logging(const std::string &filename) { Log::get_instance().set_filename(filename); }

Log::Log() : filename_(""), ofs_() {}

Log::~Log()
{
    if(ofs_.is_open()) ofs_.close();
}

Log &Log::get_instance()
{
    static Log inst;
    return inst;
}

const std::string &Log::get_filename() { return get_instance().filename_; }

void Log::set_filename(const std::string &filename)
{
    if(!filename_.empty()) return;
    filename_ = filename;
}

std::ofstream &Log::get_stream()
{
    if(!ofs_.is_open()) ofs_ = std::ofstream(filename_, std::ios_base::out);

    return ofs_;
}

std::ofstream &Log::out_stream() { return get_instance().get_stream(); }

} // namespace cg
