// Final Project - Molly Fawcett
// terrain generation via spectral synthesis (cuRAND + cuFFT + Thrust)

// Usage: terrain.exe [N] [beta] [seed] [amplitude] [output]
//   N          grid size, power of 2         (default 512)
//   beta       spectral exponent             (default 2.2)
//   seed       cuRAND seed                   (default 1234)
//   amplitude  max height                    (default 50.0)
//   output     PGM path                      (default terrain.pgm)
//  --pgm      run headless (no OpenGL window)
//  --shared   use shared memory in erosion kernel (default false)

// Much of the code used for the OpenGL rendering portion is using code from my
// Computer Graphics course (EN605.667) which provides a simple scene graph
// framework and OpenGL rendering pipeline. The code is modified to fit the needs of this project.

// the helper files from the Computer Graphics course are included in the finalproject directory,
// and they are labeled at the top of each file with a comment indicating that they are from the course.

// TerrainNode is a new scene graph node that is added to the scene graph framework to support the terrain mesh. It is defined in terrain_node.hpp and terrain_node.cpp.
// all other scene graph nodes are from the Computer Graphics course and are included in the finalproject directory.

#include "terrain.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>
#include <chrono>
#include <iostream>
#include <cstring>
#include <unistd.h>
#include <algorithm>

#include "helper_cuda.h"
#include "scene/scene.hpp"
#include "scene/graphics.hpp"
#include "common/event.hpp"
#include "shaders/lighting_shader_node.hpp"
#include "shaders/shader_src.hpp"
#include "scene/terrain_node.hpp"
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_opengl3.h"

SDL_Window *g_sdl_window = nullptr;
SDL_GLContext g_gl_context;
constexpr int32_t DRAWS_PER_SECOND = 72;
constexpr int32_t DRAW_INTERVAL_MILLIS =
    static_cast<int32_t>(1000.0 / static_cast<double>(DRAWS_PER_SECOND));
std::shared_ptr<cg::SceneNode> g_scene_root;
std::shared_ptr<cg::CameraNode> g_camera;
cg::SceneState g_scene_state;
bool g_animate = false;
bool g_forward = true;
float g_velocity = 2.0f;
int32_t g_mouse_x, g_mouse_y, g_render_width, g_render_height;
std::shared_ptr<cg::TerrainNode> g_terrain;
TerrainParams g_terrain_params;
TerrainContext g_ctx;
std::vector<cg::VertexAndNormal> g_host_verts;

TerrainTimings g_last_timings = {};
float g_copy_host_ms = 0, g_upload_gl_ms = 0;

// Builds the ImGui panel for this frame.
// Returns true if any terrain parameter changed.
bool draw_ui()
{
    bool changed = false;

    ImGui::Begin("Terrain");
    changed |= ImGui::SliderFloat("beta", &g_terrain_params.beta, 1.5f, 4.0f);
    changed |= ImGui::SliderFloat("amplitude", &g_terrain_params.amplitude, 10.0f, 300.0f);
    changed |= ImGui::SliderInt("erosion iterations", &g_terrain_params.erosionIterations, 0, 100);
    changed |= ImGui::SliderFloat("talus angle", &g_terrain_params.talusAngle, 1.0f, 89.0f);
    changed |= ImGui::SliderFloat("erosion rate", &g_terrain_params.erosionRate, 0.0f, 0.5f);
    changed |= ImGui::Checkbox("shared memory erosion", &g_terrain_params.useSharedMemory);
    if (ImGui::IsItemHovered())
    {
        ImGui::SetTooltip("Loads each block's heights into shared memory. Same terrain, compare the erosion time.");
    }

    ImGui::Separator();
    if (ImGui::BeginTable("timings", 2))
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("noise");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f ms", g_last_timings.noise);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("shape");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f ms", g_last_timings.shape);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("fft");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f ms", g_last_timings.fft);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("extract");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f ms", g_last_timings.extract);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("minmax");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f ms", g_last_timings.minmax);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("normalize");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f ms", g_last_timings.normalize);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("erosion");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f ms", g_last_timings.erosion);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("mesh");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f ms", g_last_timings.mesh);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("total");
        ImGui::TableNextColumn();
        ImGui::Text("%.3f ms", g_last_timings.total);
        ImGui::EndTable(); 
    }
    ImGui::Separator();
    ImGui::Text("copy to host  %.3f ms", g_copy_host_ms);
    ImGui::Text("upload to GL  %.3f ms", g_upload_gl_ms);
    ImGui::Text("FPS           %.1f", ImGui::GetIO().Framerate);
    ImGui::End();

    return changed;
}

// Sleep function to help run a reasonable timer
void sleep(int32_t milliseconds)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
}

void regenerate(TerrainContext &ctx, const TerrainParams &p, std::vector<cg::VertexAndNormal> &host_verts)
{
    TerrainTimings timings;
    generateTerrain(ctx, p, &timings);
    auto t0 = std::chrono::high_resolution_clock::now();
    checkCudaErrors(cudaMemcpy(host_verts.data(), ctx.d_vertices,
                               host_verts.size() * sizeof(cg::VertexAndNormal),
                               cudaMemcpyDeviceToHost));
    auto t1 = std::chrono::high_resolution_clock::now();
    g_last_timings = timings;
    g_terrain->set_vertices(host_verts.data());
    auto t2 = std::chrono::high_resolution_clock::now();

    g_copy_host_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    g_upload_gl_ms = std::chrono::duration<float, std::milli>(t2 - t1).count();
}

static bool isPowerOfTwo(int n)
{
    return n > 0 && (n & (n - 1)) == 0;
}

// Writes heights (assumed in [0, amplitude]) as pixels in an 8-bit binary PGM.
static bool writePGM(const char *path, const float *h, int N, float amplitude)
{
    FILE *f = fopen(path, "wb");
    if (!f)
        return false;
    fprintf(f, "P5\n%d %d\n255\n", N, N);
    std::vector<unsigned char> row(N);
    for (int y = 0; y < N; ++y)
    {
        for (int x = 0; x < N; ++x)
        {
            float v = amplitude > 0.0f ? h[y * N + x] / amplitude : 0.0f;
            if (v < 0.0f)
                v = 0.0f;
            if (v > 1.0f)
                v = 1.0f;
            row[x] = (unsigned char)(v * 255.0f + 0.5f);
        }
        fwrite(row.data(), 1, N, f);
    }
    fclose(f);
    return true;
}

int runHeadless(const char *outPath)
{
    printf("Terrain: N=%d beta=%.2f seed=%llu amplitude=%.1f\n",
           g_terrain_params.N, g_terrain_params.beta, g_terrain_params.seed, g_terrain_params.amplitude);

    TerrainContext ctx;
    createTerrainContext(ctx, g_terrain_params.N);

    // First run includes one-time warm-up costs (context, kernel loading).
    TerrainTimings t;
    generateTerrain(ctx, g_terrain_params, &t);

    // Second run with a different beta, same seed.
    TerrainParams p2 = g_terrain_params;
    p2.beta += 0.1f;
    TerrainTimings t2;
    generateTerrain(ctx, p2, &t2);
    generateTerrain(ctx, g_terrain_params, nullptr); // restore original for output

    printf("\nStage timings (ms)   first run   param update\n");
    printf("  noise              %9.3f   %9.3f\n", t.noise, t2.noise);
    printf("  shape spectrum     %9.3f   %9.3f\n", t.shape, t2.shape);
    printf("  inverse FFT        %9.3f   %9.3f\n", t.fft, t2.fft);
    printf("  extract real       %9.3f   %9.3f\n", t.extract, t2.extract);
    printf("  min/max            %9.3f   %9.3f\n", t.minmax, t2.minmax);
    printf("  normalize          %9.3f   %9.3f\n", t.normalize, t2.normalize);
    printf("  erosion            %9.3f   %9.3f\n", t.erosion, t2.erosion);
    printf("  build mesh         %9.3f   %9.3f\n", t.mesh, t2.mesh);
    printf("  TOTAL              %9.3f   %9.3f\n", t.total, t2.total);

    std::vector<float> h((size_t)g_terrain_params.N * g_terrain_params.N);
    checkCudaErrors(cudaMemcpy(h.data(), ctx.d_heights, h.size() * sizeof(float),
                               cudaMemcpyDeviceToHost));

    if (writePGM(outPath, h.data(), g_terrain_params.N, g_terrain_params.amplitude))
        printf("\nWrote %s\n", outPath);
    else
        fprintf(stderr, "Failed to write %s\n", outPath);

    destroyTerrainContext(ctx);
    return EXIT_SUCCESS;
}

/**
 * Reshape method. Update projection to reflect new aspect ratio.
 * @param  width  Window width
 * @param  height Window height
 */
void reshape(int32_t width, int32_t height)
{
    g_render_width = width;
    g_render_height = height;

    // Reset the viewport
    glViewport(0, 0, width, height);

    // Reset the perspective projection to reflect the change of aspect ratio
    // Make sure we cast to float so we get a fractional aspect ratio.
    g_camera->change_aspect_ratio(static_cast<float>(width) / static_cast<float>(height));
}

/**
 * Updates the view given the mouse position and whether to move
 * forward or backward.
 * @param  x        Window x position.
 * @param  y        Window y position.
 * @param  forward  Forward flag (true if moving forward).
 */
void update_view(int32_t x, int32_t y, bool forward)
{
    // Find relative dx and dy relative to center of the window
    float dx = 4.0f * ((x - (static_cast<float>(g_render_width * 0.5f))) /
                       static_cast<float>(g_render_width));
    float dy = 4.0f * (((static_cast<float>(g_render_height * 0.5f) - y)) /
                       static_cast<float>(g_render_height));
    float dz = (forward) ? g_velocity : -g_velocity;
    g_camera->move_and_turn(dx * g_velocity, dy * g_velocity, dz);
}

/**
 * Mouse handler (called when a mouse button state changes)
 */
cg::EventType handle_mouse_event(const SDL_Event &event)
{
    cg::EventType result = cg::EventType::NONE;

    switch (event.button.button)
    {
    // On a left button up event move_and_turn the view with forward motion
    case SDL_BUTTON_LEFT:
        g_forward = true;
        if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN)
        {
            g_animate = true;
            result = cg::EventType::REDRAW;
        }
        // Disable animation when the button is released
        else
            g_animate = false;
        break;
        // On a right button up event move_and_turn the view with reverse motion
    case SDL_BUTTON_RIGHT:
        g_forward = false;
        if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN)
        {
            g_animate = true;
            result = cg::EventType::REDRAW;
        }
        // Disable animation when the button is released
        else
            g_animate = false;
        break;
    }

    return result;
}

/**
 * Mouse motion handler (called when mouse button is depressed)
 */
cg::EventType handle_mouse_motion_event(const SDL_Event &event)
{
    // Update position used for changing the view and force a new view
    g_mouse_x = event.motion.x;
    g_mouse_y = event.motion.y;

    if (g_animate)
        return cg::EventType::REDRAW;
    else
        return cg::EventType::NONE;
}

/**
 * Window event handler.
 */
cg::EventType handle_window_event(const SDL_Event &event)
{
    cg::EventType result = cg::EventType::NONE;

    switch (event.type)
    {
    case SDL_EVENT_WINDOW_RESIZED:
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
        reshape(event.window.data1, event.window.data2);
        result = cg::EventType::REDRAW;
        break;
    default:
        break;
    }

    return result;
}

/**
 * Display. Clears the prior scene and draws a new one.
 */
void display()
{
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();

    if (draw_ui())
        regenerate(g_ctx, g_terrain_params, g_host_verts);

    // Clear the framebuffer and the depth buffer
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // Init scene state and draw the scene graph
    g_scene_state.init();
    g_scene_root->draw(g_scene_state);

    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    // Swap buffers
    SDL_GL_SwapWindow(g_sdl_window);
}

/**
 * Keyboard event handler.
 */
cg::EventType handle_key_event(const SDL_Event &event)
{
    cg::EventType result = cg::EventType::NONE;
    bool upper_case = (event.key.mod & SDL_KMOD_SHIFT) || (event.key.mod & SDL_KMOD_CAPS);

    switch (event.key.key)
    {
    case SDLK_ESCAPE:
        result = cg::EventType::EXIT;
        break;

    // Reset the view
    case SDLK_I:
        g_camera->set_position(cg::Point3(0.0f, -0.75f * g_terrain_params.N, 1.0f * g_terrain_params.N));
        g_camera->set_look_at_pt(cg::Point3(0.0f, 0.0f, 0.0f));
        g_camera->set_view_up(cg::Vector3(0.0f, 0.0f, 1.0f));
        result = cg::EventType::REDRAW;
        break;
    case SDLK_B: // beta
        if (upper_case)
            g_terrain_params.beta += 0.1f;
        else
            g_terrain_params.beta -= 0.1f;
        regenerate(g_ctx, g_terrain_params, g_host_verts);
        result = cg::EventType::REDRAW;
        break;
    case SDLK_A: // amplitude
        if (upper_case)
            g_terrain_params.amplitude += 0.1f;
        else
            g_terrain_params.amplitude -= 0.1f;
        regenerate(g_ctx, g_terrain_params, g_host_verts);
        result = cg::EventType::REDRAW;
        break;
    case SDLK_S: // set a new seed
        g_terrain_params.seed = SDL_GetTicks();
        regenerate(g_ctx, g_terrain_params, g_host_verts);
        result = cg::EventType::REDRAW;
        break;
    case SDLK_E: // change erosion iterations
        if (upper_case)
            g_terrain_params.erosionIterations += 5;
        else
            g_terrain_params.erosionIterations = std::max(0, g_terrain_params.erosionIterations - 5);
        regenerate(g_ctx, g_terrain_params, g_host_verts);
        result = cg::EventType::REDRAW;
        break;
    case SDLK_T: // change talus angle
        if (upper_case)
            g_terrain_params.talusAngle += 1.0f;
        else
            g_terrain_params.talusAngle -= 1.0f;
        g_terrain_params.talusAngle = std::clamp(g_terrain_params.talusAngle, 1.0f, 89.0f);
        regenerate(g_ctx, g_terrain_params, g_host_verts);
        result = cg::EventType::REDRAW;
        break;
    }
    return result;
}

/**
 * Construct lighting for this scene. Note that it is hard coded
 * into the shader node for this exercise.
 * @param  lighting  Pointer to the lighting shader node.
 */
std::shared_ptr<cg::LightNode> construct_lighting(std::shared_ptr<cg::LightingShaderNode> lighting)
{
    // Set the global light ambient
    cg::Color4 global_ambient(0.2f, 0.2f, 0.2f, 1.0f);
    lighting->set_global_ambient(global_ambient);

    // Light0 - directional light slightly slanted from above
    auto light_0 = std::make_shared<cg::LightNode>(0);
    light_0->set_diffuse(cg::Color4(0.7f, 0.7f, 0.7f, 1.0f));
    light_0->set_specular(cg::Color4(0.7f, 0.7f, 0.7f, 1.0f));
    light_0->set_position(cg::HPoint3(-1.0f, -1.0f, 1.0f, 0.0f));
    light_0->enable();

    return light_0;
}

/**
 * Construct the scene
 */
void construct_scene()
{
    // Shader node
    auto shader = std::make_shared<cg::LightingShaderNode>();
    if (!shader->create_from_source(pixel_lighting_tex_vert, pixel_lighting_tex_frag) ||
        !shader->get_locations())
    {
        exit(-1);
    }

    // Get the position, texture, and normal locations to use when constructing VAOs
    int32_t position_loc = shader->get_position_loc();
    int32_t normal_loc = shader->get_normal_loc();

    g_camera = std::make_shared<cg::CameraNode>();
    g_camera->set_position(cg::Point3(0.0f, -0.8f * g_terrain_params.N, 0.5f * g_terrain_params.N));
    g_camera->set_look_at_pt(cg::Point3(0.0f, 0.0f, 0.0f));
    g_camera->set_view_up(cg::Vector3(0.0f, 0.0f, 1.0f));                    // same as Module10, z-up
    g_camera->set_perspective(50.0f, 1.0f, 1.0f, 3.0f * g_terrain_params.N); // far plane must cover the terrain

    auto light_0 = construct_lighting(shader);

    auto terrain_material = std::make_shared<cg::PresentationNode>(cg::Color4(0.2f, 0.25f, 0.15f),
                                                                   cg::Color4(0.4f, 0.5f, 0.3f),
                                                                   cg::Color4(0.05f, 0.05f, 0.05f),
                                                                   cg::Color4(0.0f, 0.0f, 0.0f),
                                                                   5.0f);

    g_terrain = std::make_shared<cg::TerrainNode>();
    g_terrain->init(g_terrain_params.N, position_loc, normal_loc);
    auto terrain_transform = std::make_shared<cg::TransformNode>();
    g_scene_root = std::make_shared<cg::SceneNode>();
    g_scene_root->add_child(shader);
    shader->add_child(g_camera);
    g_camera->add_child(light_0);
    light_0->add_child(terrain_material);
    terrain_material->add_child(terrain_transform);
    terrain_transform->add_child(g_terrain);
}

/**
 * Handle Events function.
 */
cg::EventType handle_events()
{
    cg::EventType result = cg::EventType::NONE;
    SDL_Event e;
    while (SDL_PollEvent(&e))
    {
        ImGui_ImplSDL3_ProcessEvent(&e);
        switch (e.type)
        {
        case SDL_EVENT_QUIT:
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            result |= cg::EventType::EXIT;
            break;

        case SDL_EVENT_WINDOW_RESIZED:
        case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
            result |= handle_window_event(e);
            break;

        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (!ImGui::GetIO().WantCaptureMouse) // Only handle mouse events if ImGui is not capturing the mouse
            {
                result |= handle_mouse_event(e);
            }
            break;

        case SDL_EVENT_MOUSE_MOTION:
            if (!ImGui::GetIO().WantCaptureMouse) // Only handle mouse events if ImGui is not capturing the mouse
            {
                result |= handle_mouse_motion_event(e);
            }
            break;
        case SDL_EVENT_KEY_UP:
            break;
        case SDL_EVENT_KEY_DOWN:
            if (!ImGui::GetIO().WantCaptureKeyboard) // Only handle keyboard events if ImGui is not capturing the keyboard
            {
                result |= handle_key_event(e);
            }
            break;

        default:
            break;
        }
    }
    return result;
}

int main(int argc, char **argv)
{
    g_terrain_params.N = (argc > 1) ? atoi(argv[1]) : 512;
    g_terrain_params.beta = (argc > 2) ? (float)atof(argv[2]) : 3.0f;
    g_terrain_params.seed = (argc > 3) ? strtoull(argv[3], nullptr, 10) : 1234ULL;
    g_terrain_params.amplitude = (argc > 4) ? (float)atof(argv[4]) : 50.0f;
    g_terrain_params.erosionIterations = 10;
    g_terrain_params.talusAngle = 30.0f;
    g_terrain_params.erosionRate = 0.3f;
    g_terrain_params.spacing = 1.0f;
    // default shaRed memory usage to false, can be set to true with --shared flag
    g_terrain_params.useSharedMemory = false;
    const char *outPath = (argc > 5) ? argv[5] : "terrain.pgm";

    if (!isPowerOfTwo(g_terrain_params.N) || g_terrain_params.N < 16)
    {
        fprintf(stderr, "N must be a power of 2 (got %d) and at least 16\n", g_terrain_params.N);
        return EXIT_FAILURE;
    }

    // check --shared flag for using shared memory in erosion kernel
    // check --pgm flag for runHeadless mode (no OpenGL window)
    bool headless = false;
    for (int i = 1; i < argc; ++i)
    {
        if (strcmp(argv[i], "--shared") == 0)
        {
            g_terrain_params.useSharedMemory = true;
        }
        if (strcmp(argv[i], "--pgm") == 0)
        {
            headless = true;
        }
    }

    if (headless)
    {
        return runHeadless(outPath);
    }

    // route opengl to run on the gpu through wsl on windows
    if (access("/dev/dxg", F_OK) == 0)
        setenv("GALLIUM_DRIVER", "d3d12", 0);

    // Initialize SDL
    if (!SDL_Init(SDL_INIT_VIDEO))
    {
        std::cout << "Error initializing SDL: " << SDL_GetError() << '\n';
        exit(1);
    }

    // Initialize display mode and window
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 4);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);

    SDL_PropertiesID props = SDL_CreateProperties();
    if (props == 0)
    {
        std::cout << "Error creating SDL Window Properties: " << SDL_GetError() << '\n';
        exit(1);
    }

    SDL_SetStringProperty(
        props, SDL_PROP_WINDOW_CREATE_TITLE_STRING, "Simple Terrain Generator by Molly Fawcett");
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_RESIZABLE_BOOLEAN, true);
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_OPENGL_BOOLEAN, true);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, 800);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, 600);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_X_NUMBER, 100);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_Y_NUMBER, 100);

    g_sdl_window = SDL_CreateWindowWithProperties(props);
    if (g_sdl_window == nullptr)
    {
        std::cout << "Error initializing SDL Window" << SDL_GetError() << '\n';
        exit(1);
    }

    // Initialize OpenGL
    g_gl_context = SDL_GL_CreateContext(g_sdl_window);
    if (g_gl_context == nullptr)
    {
        std::cout << "Error creating OpenGL context: " << SDL_GetError() << '\n';
        exit(1);
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplSDL3_InitForOpenGL(g_sdl_window, g_gl_context);
    ImGui_ImplOpenGL3_Init("#version 410");

    std::cout << "OpenGL  " << glGetString(GL_VERSION) << ", GLSL "
              << glGetString(GL_SHADING_LANGUAGE_VERSION) << ", renderer: "
              << glGetString(GL_RENDERER) << '\n';

    // Set the clear color to sky blue (for the background)
    glClearColor(0.5f, 0.7f, 0.9f, 1.0f);

    construct_scene();

    glEnable(GL_DEPTH_TEST);

    // Enable back face polygon removal
    glFrontFace(GL_CCW);
    glCullFace(GL_BACK);
    glEnable(GL_CULL_FACE);

    reshape(800, 600);

    createTerrainContext(g_ctx, g_terrain_params.N);
    g_host_verts.resize((size_t)g_terrain_params.N * g_terrain_params.N); // allocate
    display();
    // generate the terrain and update the vertex buffer for the terrain node
    regenerate(g_ctx, g_terrain_params, g_host_verts);

    // Main loop
    cg::EventType event_result = cg::EventType::NONE;
    while (true)
    {
        event_result = handle_events();

        if (event_result & cg::EventType::EXIT)
            break;
        if (g_animate)
        {
            update_view(g_mouse_x, g_mouse_y, g_forward);
        }
        display();

        sleep(DRAW_INTERVAL_MILLIS);
    }

    g_terrain.reset();
    g_camera.reset();
    g_scene_root.reset();
    destroyTerrainContext(g_ctx);
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    SDL_GL_DestroyContext(g_gl_context);
    SDL_DestroyWindow(g_sdl_window);
    SDL_Quit();

    return 0;
}
