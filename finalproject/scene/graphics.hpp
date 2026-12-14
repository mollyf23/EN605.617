///============================================================================
//	Johns Hopkins University Engineering Programs for Professionals
//	605.667 Computer Graphics and 605.767 Applied Computer Graphics
//	Instructor:	Brian Russin
//
//	Author:  Brian Russin
//	File:	 graphics.hpp
//	Purpose: Central location to include OpenGL files
//============================================================================

#ifndef __SCENE_GRAPHICS_HPP__
#define __SCENE_GRAPHICS_HPP__

#if defined(BUILD_MACOS)
#include <OpenGL/gl3.h>
#include <OpenGL/gl3ext.h>
#elif defined(BUILD_LINUX)
#include <GL/gl.h>
#include <GL/glext.h>
#elif defined(BUILD_WINDOWS)
#include <GL/glew.h>
#include <windows.h>
#endif

#include <SDL3/SDL.h>

#include <iostream>

inline void print_sdl_version()
{
    int comp_version = SDL_VERSION;
    std::cout << "SDL Version (Compiled): " <<       //
        SDL_VERSIONNUM_MAJOR(comp_version) << '.' << //
        SDL_VERSIONNUM_MINOR(comp_version) << '.' << //
        SDL_VERSIONNUM_MICRO(comp_version) << '\n';

    int link_version = SDL_GetVersion();
    std::cout << "SDL Version (Linked): " <<         //
        SDL_VERSIONNUM_MAJOR(link_version) << '.' << //
        SDL_VERSIONNUM_MINOR(link_version) << '.' << //
        SDL_VERSIONNUM_MICRO(link_version) << '\n';
}

#endif
