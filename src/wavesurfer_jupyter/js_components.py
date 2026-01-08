"""JavaScript component builders for WaveSurfer visualization.

This module contains functions that generate JavaScript code snippets for various
WaveSurfer.js plugins and features. Each function is responsible for building
a specific component of the visualization.
"""

import json

from wavesurfer_jupyter.config import CustomPlotsConfig, HoverConfig, RegionConfig, RegionsPluginConfig, TimelineConfig

# Constants
CDN_BASE_URL = "https://cdn.jsdelivr.net/npm/wavesurfer.js@7/dist"
REGIONS_PLUGIN_URL = f"{CDN_BASE_URL}/plugins/regions.esm.js"
TIMELINE_PLUGIN_URL = f"{CDN_BASE_URL}/plugins/timeline.esm.js"
HOVER_PLUGIN_URL = f"{CDN_BASE_URL}/plugins/hover.esm.js"


def build_regions_components(
    viz_id: str,
    regions_config: RegionsPluginConfig,
    colored_regions: list[RegionConfig]
) -> dict[str, str]:
    """Build regions plugin JavaScript components.

    Args:
        viz_id: Unique visualization ID.
        regions_config: Regions plugin configuration.
        colored_regions: List of regions with colors assigned.

    Returns:
        Dictionary with 'import', 'init', 'add_code', and 'checkbox_html' keys.
    """
    # Convert regions to JS array
    regions_dicts = [region.to_js_dict() for region in colored_regions]
    regions_js_array = json.dumps(regions_dicts)

    # Get regions plugin config (without the regions themselves)
    regions_plugin_dict = regions_config.to_js_dict()
    regions_plugin_config_js = json.dumps(regions_plugin_dict)

    # Build import and init
    import_statement = f"import Regions from '{REGIONS_PLUGIN_URL}';"
    init_statement = f"const regionsPlugin = ws.registerPlugin(Regions.create({regions_plugin_config_js}));"

    # Build region replay handler
    enable_replay = regions_config.enable_region_replay
    region_replay_handler = ""
    if enable_replay:
        region_replay_handler = f"""
                // Region replay state
                let activeRegion = null;
                let replayEnabled = false;
                let isReplayingRegion = false;

                // Handle region click to select and play
                regionsPlugin.on('region-clicked', (region, e) => {{
                    e.stopPropagation();
                    activeRegion = region;

                    // Play the region
                    region.play();
                    isReplayingRegion = true;

                    // Update play button
                    playButton.textContent = '⏸ Pause';
                }});

                // Handle region playback end
                regionsPlugin.on('region-out', (region) => {{
                    if (isReplayingRegion && replayEnabled && activeRegion === region) {{
                        region.play();
                    }}
                }});

                // Handle checkbox change
                const replayCheckbox = document.getElementById('replay-checkbox-{viz_id}');
                if (replayCheckbox) {{
                    replayCheckbox.addEventListener('change', (e) => {{
                        replayEnabled = e.target.checked;

                        // If disabling replay while playing, stop after current iteration
                        if (!replayEnabled) {{
                            // isReplayingRegion will be set to false on next region-out
                        }}

                        // If enabling replay and a region is active and playing, ensure it loops
                        if (replayEnabled && activeRegion && ws.isPlaying() && isReplayingRegion) {{
                            // Will loop on next region-out event
                        }}
                    }});
                }}

                // Clear active region when playback stops
                ws.on('pause', () => {{
                    if (!ws.isPlaying()) {{
                        isReplayingRegion = false;
                    }}
                }});

                ws.on('finish', () => {{
                    isReplayingRegion = false;
                    activeRegion = null;
                }});
                """

    # Build regions add code
    add_code = f"""
            // Add regions after audio is loaded
            ws.on('ready', () => {{
                const regionsData = {regions_js_array};
                regionsData.forEach(regionData => {{
                    const region = regionsPlugin.addRegion(regionData);

                    // Apply text styling if specified
                    if (region.element) {{
                        const textEl = region.element.querySelector('[part="region-content"]');
                        if (textEl) {{
                            if (regionData.textColor) {{
                                textEl.style.color = regionData.textColor;
                            }}
                            if (regionData.fontSize) {{
                                textEl.style.fontSize = regionData.fontSize;
                            }}
                            if (regionData.fontFamily) {{
                                textEl.style.fontFamily = regionData.fontFamily;
                            }}
                        }}
                    }}
                }});
            }});

            {region_replay_handler}
            """

    # Build replay checkbox HTML
    checkbox_html = ""
    if enable_replay:
        checkbox_html = f"""
            <label style="margin-left: 15px; cursor: pointer; user-select: none;">
                <input type="checkbox" id="replay-checkbox-{viz_id}" style="cursor: pointer; margin-right: 5px;">
                Replay region
            </label>
            """

    return {
        'import': import_statement,
        'init': init_statement,
        'add_code': add_code,
        'checkbox_html': checkbox_html,
    }


def build_timeline_component(timeline_config: TimelineConfig) -> dict[str, str]:
    """Build timeline plugin JavaScript components.

    Args:
        timeline_config: Timeline plugin configuration.

    Returns:
        Dictionary with 'import' and 'init' keys.
    """
    timeline_js_dict = timeline_config.to_js_dict()
    timeline_js = json.dumps(timeline_js_dict)

    import_statement = f"import Timeline from '{TIMELINE_PLUGIN_URL}';"
    init_statement = f"ws.registerPlugin(Timeline.create({timeline_js}));"

    return {
        'import': import_statement,
        'init': init_statement,
    }


def build_hover_component(hover_config: HoverConfig) -> dict[str, str]:
    """Build hover plugin JavaScript components.

    Args:
        hover_config: Hover plugin configuration.

    Returns:
        Dictionary with 'import' and 'init' keys.
    """
    hover_js_dict = hover_config.to_js_dict()

    # Build hover config with formatTimeCallback function
    hover_params = []
    for key, value in hover_js_dict.items():
        hover_params.append(f"{key}: {json.dumps(value)}")
    hover_params.append(
        "formatTimeCallback: (seconds) => {"
        + "const s = Math.floor(seconds);"
        + "const ms = Math.floor((seconds - s) * 1000);"
        + "return `${s}s ${ms}ms`;"
        + "}"
    )
    hover_js = "{" + ", ".join(hover_params) + "}"

    import_statement = f"import Hover from '{HOVER_PLUGIN_URL}';"
    init_statement = f"ws.registerPlugin(Hover.create({hover_js}));"

    return {
        'import': import_statement,
        'init': init_statement,
    }


def build_zoom_control(viz_id: str, is_scrollable: bool, min_zoom: int, current_zoom: int) -> dict[str, str]:
    """Build zoom control HTML and JavaScript.

    Args:
        viz_id: Unique visualization ID.
        is_scrollable: Whether scrollable mode is enabled.
        min_zoom: Minimum zoom level in pixels per second.
        current_zoom: Current/initial zoom level.

    Returns:
        Dictionary with 'html' and 'js' keys. Empty strings if not scrollable.
    """
    if not is_scrollable:
        return {'html': '', 'js': ''}

    max_zoom = 1000  # Reasonable maximum

    # Ensure current_zoom is valid for the slider
    if current_zoom < min_zoom:
        current_zoom = min_zoom

    label_style = (
        "margin-left: 15px; display: flex; align-items: center; "
        "gap: 5px; font-family: sans-serif; font-size: 14px;"
    )
    input_style = "width: 100px;"

    html = f"""
            <label style="{label_style}">
                Zoom:
                <input type="range" id="zoom-{viz_id}" min="{min_zoom}"
                       max="{max_zoom}" value="{current_zoom}"
                       style="{input_style}">
            </label>
            """

    js = f"""
            // Update zoom level on slider change (wait for decode event)
            ws.once('decode', () => {{
                const zoomSlider = document.getElementById('zoom-{viz_id}');
                if (zoomSlider) {{
                    zoomSlider.addEventListener('input', (e) => {{
                        const minPxPerSec = e.target.valueAsNumber;
                        ws.zoom(minPxPerSec);
                    }});
                }}
            }});
            """

    return {'html': html, 'js': js}


def build_custom_plots_components(
    viz_id: str,
    plots_config: CustomPlotsConfig,
    is_scrollable: bool
) -> dict[str, str]:
    """Build custom plots HTML and JavaScript.

    Args:
        viz_id: Unique visualization ID.
        plots_config: Custom plots configuration.
        is_scrollable: Whether scrollable mode is enabled.

    Returns:
        Dictionary with 'html' and 'js' keys.
    """
    # Generate HTML for plot containers
    plots_containers = []
    for idx, plot in enumerate(plots_config.plots):
        plot_id = f"{viz_id}-plot-{idx}"
        margin_top = plots_config.spacing if idx > 0 else 0

        plot_style = (
            f"width: 100%; height: {plot.height}px; "
            f"margin-top: {margin_top}px; margin-bottom: 5px; "
            f"border: 1px solid #ddd; border-radius: 4px; "
            f"background-color: {plot.background_color}; "
            f"position: relative;"
        )

        label_html = ""
        if plot.label:
            label_style = (
                "position: absolute; left: 5px; top: 5px; "
                f"color: {plot.y_axis_label_color}; "
                "font-family: sans-serif; font-size: 12px; "
                "font-weight: bold; background: rgba(255, 255, 255, 0.7); "
                "padding: 2px 5px; border-radius: 3px; z-index: 10;"
            )
            label_html = f'<div style="{label_style}">{plot.label}</div>'

        plot_html = f'''
            <div style="{plot_style}">
                {label_html}
                <canvas id="{plot_id}" style="width: 100%; height: 100%; display: block;"></canvas>
            </div>
            '''
        plots_containers.append(plot_html)

    html = "\n".join(plots_containers)

    # Generate JavaScript data embedding and rendering code
    plots_data = plots_config.to_js_dict()
    plots_data_json = json.dumps(plots_data)

    js = f'''
            // Custom plots rendering
            const customPlotsData = {plots_data_json};

            const customPlots = customPlotsData.plots.map((plotData, plotIdx) => {{
                const canvas = document.getElementById('{viz_id}-plot-' + plotIdx);
                if (!canvas) return null;

                const ctx = canvas.getContext('2d');

                // Set canvas resolution to match display size
                const updateCanvasSize = () => {{
                    const rect = canvas.getBoundingClientRect();
                    canvas.width = rect.width * window.devicePixelRatio;
                    canvas.height = rect.height * window.devicePixelRatio;
                    ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
                }};
                updateCanvasSize();

                // Calculate Y-axis range
                let yMin = plotData.yMin;
                let yMax = plotData.yMax;

                if (plotData.normalize) {{
                    yMin = 0;
                    yMax = 1;
                }} else if (yMin === undefined || yMax === undefined) {{
                    // Auto-scale
                    yMin = Math.min(...plotData.values);
                    yMax = Math.max(...plotData.values);
                    const range = yMax - yMin;
                    const padding = range * 0.1;
                    yMin -= padding;
                    yMax += padding;
                }}

                const drawPlot = (startTime, endTime) => {{
                    const rect = canvas.getBoundingClientRect();
                    const width = rect.width;
                    const height = rect.height;

                    // Clear canvas
                    ctx.clearRect(0, 0, width, height);

                    // Filter data to visible time range
                    const visibleIndices = [];
                    for (let i = 0; i < plotData.times.length; i++) {{
                        if (plotData.times[i] >= startTime && plotData.times[i] <= endTime) {{
                            visibleIndices.push(i);
                        }}
                    }}

                    if (visibleIndices.length === 0) return;

                    // Draw grid if enabled
                    if (plotData.showGrid) {{
                        ctx.strokeStyle = plotData.gridColor;
                        ctx.lineWidth = 1;
                        const numLines = 5;
                        for (let i = 0; i <= numLines; i++) {{
                            const y = (height / numLines) * i;
                            ctx.beginPath();
                            ctx.moveTo(0, y);
                            ctx.lineTo(width, y);
                            ctx.stroke();
                        }}
                    }}

                    // Draw Y-axis labels if enabled
                    if (plotData.showYAxis) {{
                        ctx.fillStyle = plotData.yAxisLabelColor;
                        ctx.font = '10px sans-serif';
                        ctx.textAlign = 'right';

                        const labelValues = [yMax, (yMax + yMin) / 2, yMin];
                        const labelPositions = [15, height / 2, height - 5];

                        labelValues.forEach((value, idx) => {{
                            ctx.fillText(value.toFixed(2), width - 5, labelPositions[idx]);
                        }});
                    }}

                    // Normalize values if requested
                    let values = plotData.values;
                    if (plotData.normalize) {{
                        const min = Math.min(...values);
                        const max = Math.max(...values);
                        const range = max - min;
                        values = values.map(v => (v - min) / range);
                    }}

                    // Map time and value to canvas coordinates
                    const mapX = (time) => ((time - startTime) / (endTime - startTime)) * width;
                    const mapY = (value) => height - ((value - yMin) / (yMax - yMin)) * height;

                    // Draw fill if specified
                    if (plotData.fillColor) {{
                        ctx.fillStyle = plotData.fillColor;
                        ctx.beginPath();
                        ctx.moveTo(mapX(plotData.times[visibleIndices[0]]), height);

                        for (const i of visibleIndices) {{
                            ctx.lineTo(mapX(plotData.times[i]), mapY(values[i]));
                        }}

                        ctx.lineTo(mapX(plotData.times[visibleIndices[visibleIndices.length - 1]]), height);
                        ctx.closePath();
                        ctx.fill();
                    }}

                    // Draw line
                    ctx.strokeStyle = plotData.lineColor;
                    ctx.lineWidth = plotData.lineWidth;
                    ctx.lineCap = 'round';
                    ctx.lineJoin = 'round';
                    ctx.beginPath();

                    const firstIdx = visibleIndices[0];
                    ctx.moveTo(mapX(plotData.times[firstIdx]), mapY(values[firstIdx]));

                    for (const i of visibleIndices) {{
                        ctx.lineTo(mapX(plotData.times[i]), mapY(values[i]));
                    }}

                    ctx.stroke();
                }};

                return {{ canvas, drawPlot, plotData }};
            }});

            // Function to redraw all custom plots
            const redrawCustomPlots = () => {{
                if (!ws.getDuration()) return;

                const duration = ws.getDuration();
                let startTime = 0;
                let endTime = duration;

                // If scrollable, get visible time range
                if ({str(is_scrollable).lower()}) {{
                    const waveformWrapper = ws.getWrapper();
                    if (waveformWrapper) {{
                        const scrollLeft = waveformWrapper.scrollLeft;
                        const scrollWidth = waveformWrapper.scrollWidth;
                        const clientWidth = waveformWrapper.clientWidth;

                        startTime = (scrollLeft / scrollWidth) * duration;
                        endTime = ((scrollLeft + clientWidth) / scrollWidth) * duration;
                    }}
                }}

                customPlots.forEach(plot => {{
                    if (plot) plot.drawPlot(startTime, endTime);
                }});
            }};

            // Redraw on various events
            ws.on('decode', redrawCustomPlots);
            ws.on('zoom', redrawCustomPlots);
            ws.on('scroll', redrawCustomPlots);
            ws.on('redraw', redrawCustomPlots);

            // Handle window resize
            window.addEventListener('resize', () => {{
                customPlots.forEach(plot => {{
                    if (plot) {{
                        const rect = plot.canvas.getBoundingClientRect();
                        plot.canvas.width = rect.width * window.devicePixelRatio;
                        plot.canvas.height = rect.height * window.devicePixelRatio;
                        const ctx = plot.canvas.getContext('2d');
                        ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
                    }}
                }});
                redrawCustomPlots();
            }});
            '''

    return {'html': html, 'js': js}
