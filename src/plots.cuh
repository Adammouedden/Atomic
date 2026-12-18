#pragma once

// --- GUI (host side only) ---
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "implot.h"
#include <GLFW/glfw3.h>
#include <vector>
#include <string>
#include <cstdio>
#include <cstring>

// One series. Leave x as nullptr to plot y against its index (0,1,2,...).
struct Line
{
    const char*  label;
    const float* y;
    int          n;
    const float* x = nullptr;

    // Styling. dashed draws every other pair as a segment, so a line that
    // exactly overlaps the one beneath it is still readable.
    bool   dashed = false;
    ImVec4 color  = IMPLOT_AUTO_COL;   // AUTO = next colormap colour
    float  weight = 0.0f;              // 0 = use the shared default

    // Read every stride-th element. Batched training writes one entry per
    // batch, spaced batch_size apart, so stride skips the untouched slots.
    int    stride = 1;
};

// One chart, holding any number of lines.
struct Chart
{
    const char*       title;
    const char*       x_label;
    const char*       y_label;
    std::vector<Line> lines;
    bool              log_y = false;
    bool              equal = false;   // true = 1 unit on x and y occupy equal pixels
};

// One table column. values == nullptr prints the row index instead.
// If plus is set the cell renders "sum = values + plus", matching the
// "new weight = old weight + update" print.
struct Column
{
    const char*  label;
    const float* values = nullptr;
    const float* plus   = nullptr;
};

// One table: a window into rows [first_row, first_row + rows) of its columns.
struct Table
{
    const char*         title;
    int                 first_row;     // element offset of the first row
    int                 rows;
    std::vector<Column> columns;
    int                 stride = 1;    // elements between consecutive rows
};

// Four decimals with trailing zeros trimmed, never going below two:
//   1.0000 -> 1.00    0.5500 -> 0.55    0.0066 -> 0.0066
inline void fmt_float(char* buf, int cap, float v)
{
    snprintf(buf, cap, "%.4f", v);
    const char* dot = strchr(buf, '.');
    if (!dot) return;

    int len = (int)strlen(buf);
    const int min_decimals = 2;
    while (len - (int)(dot - buf) - 1 > min_decimals && buf[len - 1] == '0')
        buf[--len] = '\0';
}

// Opens a window with the charts in a grid and the tables in a side panel.
// Returns when the window is closed.
inline void show_charts(const char* window_title, std::vector<Chart> charts,
                        std::vector<Table> tables = {})
{
    if (!glfwInit()) { fprintf(stderr, "glfwInit failed\n"); return; }
    glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);   // fill the screen by default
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

    // Near-square grid: 4 charts -> 2x2, 3 -> 2x2, 2 -> 2x1.
    const int count = (int)charts.size();
    int cols = 1; while (cols * cols < count) cols++;
    const int rows = (count + cols - 1) / cols;

    // In/out: ImPlot rewrites these when you drag the splitters between cells,
    // so keeping them alive across frames makes the reshaping persist.
    std::vector<float> row_ratios(rows, 1.0f);
    std::vector<float> col_ratios(cols, 1.0f);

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

        // Side panel for the tables, charts take what is left.
        const ImVec2 full = ImGui::GetContentRegionAvail();
        float panel_w = 0.0f;
        if (!tables.empty())
        {
            panel_w = full.x * 0.34f;
            if (panel_w < 360.0f)      panel_w = 360.0f;
            if (panel_w > full.x*0.5f) panel_w = full.x * 0.5f;
        }

        ImGui::BeginChild("##charts_pane", ImVec2(full.x - panel_w, 0));

        // Square cells: take the smaller of the two fits, so the grid never
        // stretches into the short, wide strips it had before.
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float  fit_w = avail.x / (float)cols;
        const float  fit_h = avail.y / (float)rows;
        const float  side  = fit_w < fit_h ? fit_w : fit_h;
        const ImVec2 grid(side * (float)cols, side * (float)rows);

        if (grid.x < avail.x)   // centre the grid in the leftover width
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (avail.x - grid.x) * 0.5f);

        if (ImPlot::BeginSubplots("##charts", rows, cols, grid,
                                  ImPlotSubplotFlags_None,
                                  row_ratios.data(), col_ratios.data()))
        {
            for (const Chart& c : charts)
            {
                // Fit once; afterwards the view is yours to drag and scroll.
                if (first_frame) ImPlot::SetNextAxesToFit();

                // Size is ignored inside a subplot context.
                if (ImPlot::BeginPlot(c.title, ImVec2(),
                                      c.equal ? ImPlotFlags_Equal : ImPlotFlags_None))
                {
                    ImPlot::SetupAxes(c.x_label, c.y_label);
                    if (c.log_y) ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
                    ImPlot::SetupLegend(ImPlotLocation_NorthWest);

                    for (const Line& l : c.lines)
                    {
                        ImPlotSpec ls = spec;
                        ls.LineColor = l.color;
                        if (l.weight > 0.0f) ls.LineWeight = l.weight;
                        if (l.stride > 1) ls.Stride = (int)(l.stride * sizeof(float));
                        if (l.dashed)
                        {
                            ls.Flags  = ImPlotLineFlags_Segments;  // no native dash
                            ls.Marker = ImPlotMarker_None;
                        }
                        if (l.x) ImPlot::PlotLine(l.label, l.x, l.y, l.n, ls);
                        else     ImPlot::PlotLine(l.label, l.y, l.n, 1.0, 0.0, ls);
                    }
                    ImPlot::EndPlot();
                }
            }
            ImPlot::EndSubplots();
        }

        ImGui::EndChild();

        if (!tables.empty())
        {
            ImGui::SameLine();
            ImGui::BeginChild("##tables_pane", ImVec2(0, 0));

            for (const Table& t : tables)
            {
                ImGui::SeparatorText(t.title);

                const int ncol = (int)t.columns.size();
                if (ImGui::BeginTable(t.title, ncol,
                        ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                        ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp,
                        ImVec2(0, 320)))
                {
                    ImGui::TableSetupScrollFreeze(0, 1);          // header stays put
                    for (const Column& c : t.columns)
                        ImGui::TableSetupColumn(c.label);
                    ImGui::TableHeadersRow();

                    ImGuiListClipper clipper;                    // only draw what is visible
                    clipper.Begin(t.rows);
                    while (clipper.Step())
                    {
                        for (int r = clipper.DisplayStart; r < clipper.DisplayEnd; r++)
                        {
                            const int src = t.first_row + r * t.stride;
                            ImGui::TableNextRow();
                            for (int ci = 0; ci < ncol; ci++)
                            {
                                ImGui::TableSetColumnIndex(ci);
                                const Column& c = t.columns[ci];
                                char b[32];
                                if (!c.values) { ImGui::Text("%d", src); }
                                else if (c.plus)
                                {
                                    char a[32], pl[32];
                                    fmt_float(b,  sizeof b,  c.values[src] + c.plus[src]);
                                    fmt_float(a,  sizeof a,  c.values[src]);
                                    fmt_float(pl, sizeof pl, c.plus[src]);
                                    ImGui::Text("%s = %s + %s", b, a, pl);
                                }
                                else
                                {
                                    fmt_float(b, sizeof b, c.values[src]);
                                    ImGui::Text("%s", b);
                                }
                            }
                        }
                    }
                    ImGui::EndTable();
                }
            }
            ImGui::EndChild();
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

// ---------------------------------------------------------------------------
// Convenience wrapper: hand it a Neuron, get a window.
//
// A template so this header stays self-contained and needs no knowledge of the
// Neuron type — it is only instantiated at the call site, where Neuron is a
// complete type. Anything exposing a `training_history` with these tensors works.
// ---------------------------------------------------------------------------
template <typename NeuronT>
inline void plot_neuron(const NeuronT& node, int steps_per_epoch = 0,
                        int batch_size = 1, const char* window_title = "Training")
{
    const auto& h = node.training_history;
    const int   n = h.num_training_steps;

    // With batching the kernel writes one entry per batch, batch_size apart,
    // so there are n / batch_size real points and the rest is untouched memory.
    const int bs  = batch_size > 0 ? batch_size : 1;
    const int pts = n / bs;

    // One line per weight, so this works for a neuron of any width.
    std::vector<std::string> names(h.neuron_size);   // pre-sized: c_str() stays valid
    std::vector<Line>        weights;
    for (int w = 0; w < h.neuron_size; w++)
    {
        names[w] = "w[" + std::to_string(w) + "]";
        weights.push_back({ names[w].c_str(), h.weight_history.data[w], pts,
                            nullptr, false, IMPLOT_AUTO_COL, 0.0f, bs });
    }

    // One table per epoch. steps_per_epoch <= 0 means treat it all as one.
    const int per_elems = steps_per_epoch > 0 ? steps_per_epoch : n;
    const int per_rows  = per_elems / bs;
    const int epochs    = (n + per_elems - 1) / per_elems;

    std::vector<std::string> titles(epochs);         // pre-sized, same reason
    std::vector<Table>       tables;
    for (int e = 0; e < epochs; e++)
    {
        titles[e] = "Epoch " + std::to_string(e);
        const int first = e * per_elems;
        int rows = per_rows;
        if (first + rows * bs > n) rows = (n - first) / bs;

        tables.push_back({ titles[e].c_str(), first, rows, {
            { "Step" },                                        // nullptr -> element index
            { "x",      h.input_history.data      },
            { "y",      h.target_history.data     },
            { "y_hat",  h.prediction_history.data },
            { "L",      h.loss_history.data       },
            { "dG",     h.gradient_history.data   },
            { "new w = old w + update", h.weight_history.data[0], h.update_history.data },
        }, bs });
    }

    show_charts(window_title, {
        { "Function", "x", "f(x)",
            // Approximation first (underneath), true function dashed and
            // translucent on top, so a perfect fit still shows both.
            { { "approx  y_hat", h.prediction_history.data, pts, h.input_history.data,
                false, IMPLOT_AUTO_COL, 0.0f, bs },
              { "true  f(x)", h.target_history.data, pts, h.input_history.data,
                true, ImVec4(1.0f, 1.0f, 1.0f, 0.55f), 5.0f, bs } } },
        { "Loss per step", "step", "L",
            { { "L", h.loss_history.data, pts, nullptr, false, IMPLOT_AUTO_COL, 0.0f, bs } },
            true },                                            // log_y
        { "Gradient per step", "step", "dG",
            { { "dG", h.gradient_history.data, pts, nullptr, false, IMPLOT_AUTO_COL, 0.0f, bs } } },
        { "Weight per step", "step", "w", weights },
    }, tables);
}
