#pragma once

// --- GUI (host side only) ---
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "implot.h"
#include <GLFW/glfw3.h>
#include <vector>

// One series. Leave x as nullptr to plot y against its index (0,1,2,...).
struct Line
{
    const char*  label;
    const float* y;
    int          n;
    const float* x = nullptr;
};

// One chart, holding any number of lines.
struct Chart
{
    const char*       title;
    const char*       x_label;
    const char*       y_label;
    std::vector<Line> lines;
    bool              log_y = false;
};

// Opens a window, stacks the charts vertically, returns when it is closed.
inline void show_charts(const char* window_title, std::vector<Chart> charts)
{
    if (!glfwInit()) { fprintf(stderr, "glfwInit failed\n"); return; }
    GLFWwindow* window = glfwCreateWindow(1480, 960, window_title, nullptr, nullptr);
    if (!window) { fprintf(stderr, "window creation failed\n"); glfwTerminate(); return; }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 130");

    ImGui::GetStyle().FontScaleMain = 1.45f;          // readable text
    ImPlot::GetStyle().PlotPadding  = ImVec2(14, 14);

    ImPlotSpec spec;                                  // same look for every line
    spec.Marker     = ImPlotMarker_Circle;
    spec.MarkerSize = 5.0f;
    spec.LineWeight = 3.0f;

    bool first_frame = true;

    while (!glfwWindowShouldClose(window))
    {
        glfwPollEvents();
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(vp->WorkSize);
        ImGui::Begin(window_title, nullptr, ImGuiWindowFlags_NoDecoration);

        const float h = ImGui::GetContentRegionAvail().y / (float)charts.size() - 10.0f;

        for (const Chart& c : charts)
        {
            // Fit to the data on the first frame only; afterwards the view is
            // yours to drag and scroll. ImPlotAxisFlags_AutoFit would instead
            // refit every frame and lock the axes, blocking panning.
            if (first_frame) ImPlot::SetNextAxesToFit();

            if (ImPlot::BeginPlot(c.title, ImVec2(-1, h)))
            {
                ImPlot::SetupAxes(c.x_label, c.y_label);
                if (c.log_y) ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
                ImPlot::SetupLegend(ImPlotLocation_NorthWest);

                for (const Line& l : c.lines)
                {
                    if (l.x) ImPlot::PlotLine(l.label, l.x, l.y, l.n, spec);
                    else     ImPlot::PlotLine(l.label, l.y, l.n, 1.0, 0.0, spec);
                }
                ImPlot::EndPlot();
            }
        }

        first_frame = false;
        ImGui::End();

        ImGui::Render();
        int fw, fh;
        glfwGetFramebufferSize(window, &fw, &fh);
        glViewport(0, 0, fw, fh);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
}
