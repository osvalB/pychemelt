import numpy as np

import plotly.graph_objs as go

from dataclasses import dataclass

from plotly.subplots import make_subplots

from .processing import (
    get_colors_from_numeric_values,
    combine_sequences,
    oligomer_number,
    subset_data
)

from .math import (
    shift_temperature,
)

__all__ = [
    "PlotConfig",
    "AxisConfig",
    "LayoutConfig",
    "LegendConfig",
    "config_fig",
    "plot_unfolding",
    "plot_residuals",
    "plot_baselines"
]

def model_baselines(x, a, b, c=None, kind=None):
    """
    Encoding functions for baseline fitting
    """

    if kind == "constant":
        return a * np.ones_like(x)
    if kind == "linear":
        return a + x * b
    elif kind == "quadratic":
        return a + b * x + c * np.square(x)
    else:
        return a + b * np.exp(-c * x)




@dataclass
class PlotConfig:
    """General plot configuration"""
    width: int = 1000
    height: int = 800
    type: str = "png"
    font_size: int = 16
    marker_size: int = 8
    line_width: int = 3

@dataclass
class AxisConfig:
    """Axis styling configuration"""
    showgrid_x: bool = True
    showgrid_y: bool = True
    n_y_axis_ticks: int = 5
    linewidth: int = 1
    tickwidth: int = 1
    ticklen: int = 5
    gridwidth: int = 1

@dataclass
class LayoutConfig:
    """Layout and spacing configuration"""
    show_subplot_titles: bool = False
    vertical_spacing: float = 0.1

@dataclass
class LegendConfig:
    """Legend and labeling configuration"""
    color_bar_length = 0.4
    color_bar_orientation = "v"
    color_bar_x_pos = 1.05
    color_bar_y_pos = 0.5


def config_fig(fig,
               plot_width=800,
               plot_height=600,
               plot_type="png",
               plot_title_for_download="plot"):
    """
    Configure plotly figure with download options and toolbar settings.

    Parameters
    ----------
    fig : go.Figure
        Plotly figure object
    plot_width : int, default 800
        Width of the plot in pixels
    plot_height : int, default 600
        Height of the plot in pixels
    plot_type : str, default "png"
        Format for downloading the plot (e.g., "png", "jpeg")
    plot_title_for_download : str, default "plot"
        Title for the downloaded plot file

    Returns
    -------
    go.Figure
        Configured plotly figure
    """

    # Append the file extension to the title for download
    plot_title_for_download += f".{plot_type}"

    config = {
        'toImageButtonOptions': {
            'format': plot_type,
            'filename': plot_title_for_download,
            'width': plot_width,
            'height': plot_height
        },
        'displaylogo': False,
        'modeBarButtonsToRemove': [
            'sendDataToCloud',
            'hoverClosestCartesian',
            'hoverCompareCartesian',
            'lasso2d',
            'select2d'
        ]
    }

    fig.update_layout(
        width=plot_width,
        height=plot_height
    )

    fig._config = config

    return fig

def plot_unfolding(
        pychemelt_sample,
        plot_derivative = False,
        plot_baseline_df = False,
        plot_config: PlotConfig = None,
        axis_config: AxisConfig = None,
        layout_config: LayoutConfig = None,
        legend_config: LegendConfig = None,
        use_scaled_data = False):

    """
    Plot the unfolding curves, including the signal and the predicted curves

    Parameters
    ----------

    pychemelt_sample:
        pychemelt.Sample object
    plot_derivative: bool
        Whether to plot the derivative of the signal
    plot_baseline_df: bool
        Whether to overlay baselines from pychemelt_sample.baseline_df (if available)
    plot_config : PlotConfig, optional
        Configuration for the overall plot
    axis_config : AxisConfig, optional
        Configuration for the axes
    layout_config : LayoutConfig, optional
        Configuration for the layout
    legend_config : LegendConfig, optional
        Configuration for the legend
    use_scaled_data: bool
        Whether to use the scaled data for plotting (if True, the scaled signal and predicted curves will be plotted instead of the raw data)
        The scaling is obtained from the scale factor of the global-global-global fit

    """

    # Verify that plot_scaled_data and plot_baseline_df are not both True
    if plot_baseline_df and use_scaled_data:
        raise ValueError("Cannot plot scaled data and baseline_df at the same time. Please choose one or the other.")

    # Set defaults for configuration objects
    plot_config = plot_config or PlotConfig()
    axis_config = axis_config or AxisConfig()
    layout_config = layout_config or LayoutConfig()
    legend_config = legend_config or LegendConfig()

    fittings_done = pychemelt_sample.global_fit_params is not None

    # Older saved fits may have predicted derivatives without their grids.
    if (
        (plot_derivative and getattr(pychemelt_sample, "deriv_lst_multiple", None) is None)
        or (fittings_done and getattr(pychemelt_sample, "predicted_deriv_lst_multiple", None) is None)
        or (plot_derivative and fittings_done
            and getattr(pychemelt_sample, "predicted_temp_deriv_lst_multiple", None) is None)
    ):
        pychemelt_sample.estimate_derivative()

    # Extract the minimum and maximum denaturation concentration
    concs = pychemelt_sample.denaturant_concentrations

    # Adjusting scale depending on highest concentration
    scale = "M"

    if np.max(concs) < 1e-1:
        concs = concs * 1e3
        scale = "mM"
    if np.max(concs) < 1e-1:
        concs = concs * 1e3
        scale = "μM"

    min_conc = np.min(concs)
    max_conc = np.max(concs)

    colors = get_colors_from_numeric_values(concs, min_conc, max_conc)

    n_subplots = pychemelt_sample.nr_signals

    # Set number of rows: 2 if less than 8 plots, else 3
    nrows = 2 if n_subplots < 9 else 3
    nrows = min(nrows, n_subplots)  # Do not exceed the number of plots - case n equal 1

    ncols = int(np.ceil(n_subplots / nrows))

    baseline_df = getattr(pychemelt_sample, "baseline_df", None)
    plot_baseline_df = (
        plot_baseline_df
        and not plot_derivative
        and baseline_df is not None
        and {"Temperature ({})".format(pychemelt_sample.temp_units_str), "Baseline", "State", "Signal"}.issubset(set(baseline_df.columns))
    )

    row_arr = np.arange(1, nrows + 1)
    col_arr = np.arange(1, ncols + 1)
    # Row and column counters for subplotting
    row_col_info = combine_sequences(row_arr, col_arr)

    subplot_titles = pychemelt_sample.signal_names

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        shared_xaxes=True,
        shared_yaxes=False,
        vertical_spacing=layout_config.vertical_spacing,
        subplot_titles=subplot_titles)

    subplot_idx = 0

    ys_fit = None

    nr_den = pychemelt_sample.nr_den

    for i in range(n_subplots):

        row = row_col_info[subplot_idx][0]
        col = row_col_info[subplot_idx][1]

        if plot_derivative:
            # Interpolation can change both the spacing and the number of points.
            xs = pychemelt_sample.temp_deriv_lst_multiple[i]
            ys = pychemelt_sample.deriv_lst_multiple[i]
            if fittings_done:
                if pychemelt_sample.max_points is not None:
                    xs = [subset_data(t, pychemelt_sample.max_points) for t in xs]
                    ys = [subset_data(y, pychemelt_sample.max_points) for y in ys]
                xs_fit = pychemelt_sample.predicted_temp_deriv_lst_multiple[i]
                ys_fit = pychemelt_sample.predicted_deriv_lst_multiple[i]
        elif fittings_done:
            # Raw measurements and model predictions share the fitting grid.
            xs = pychemelt_sample.temp_lst_expanded[i * nr_den:(i + 1) * nr_den]
            xs_fit = xs
            if use_scaled_data:
                ys_fit = pychemelt_sample.predicted_lst_multiple_scaled[i]
                ys = pychemelt_sample.signal_lst_multiple_scaled[i]
                if pychemelt_sample.max_points is not None:
                    ys = [subset_data(y, pychemelt_sample.max_points) for y in ys]
            else:
                ys_fit = pychemelt_sample.predicted_lst_multiple[i]
                ys = pychemelt_sample.signal_lst_expanded[i * nr_den:(i + 1) * nr_den]
        else:
            xs = pychemelt_sample.temp_lst_multiple[i]
            ys = pychemelt_sample.signal_lst_multiple[i]

        for j,conc in enumerate(concs):

            color = colors[j]

            x = xs[j]
            y = ys[j]

            fig.add_trace(
                go.Scatter(
                    x=x, y=y, mode='markers',
                    marker=dict(size=plot_config.marker_size, color=color),
                    name=f'{conc:.2f} {scale}',
                    showlegend=False
                ),
                row=row, col=col
            )

            if fittings_done:

                # count np.nans in ys_fit
                ys_fit_j = ys_fit[j]

                fig.add_trace(
                    go.Scatter(
                        x=xs_fit[j], y=ys_fit_j, mode='lines',
                        line=dict(color='black', width=plot_config.line_width),
                        showlegend=False,
                        hoverinfo='skip',
                        hovertemplate=None
                    ),
                    row=row, col=col
                )

        if plot_baseline_df:
            signal_name = pychemelt_sample.signal_names[i]
            signal_baseline_df = baseline_df[baseline_df['Signal'] == signal_name]

            for state_name in ['Native', 'Unfolded']:
                state_df = signal_baseline_df[signal_baseline_df['State'] == state_name]

                fig.add_trace(
                    go.Scatter(
                        x=state_df['Temperature ({})'.format(pychemelt_sample.temp_units_str)].to_numpy(),
                        y=state_df['Baseline'].to_numpy(),
                        mode='lines',
                        line=dict(color='red', width=plot_config.line_width, dash='dash'),
                        showlegend=False,
                        hoverinfo='skip',
                        hovertemplate=None
                    ),
                    row=row, col=col
                )

        subplot_idx += 1

    # Update subplot layout with white background and axis styling
    fig.update_layout(
        font_family="Roboto",
        font_color="black",
        plot_bgcolor='white',
        paper_bgcolor='white',
        legend=dict(font=dict(size=plot_config.font_size - 1))
    )

    for i in range(n_subplots):

        row = row_col_info[i][0]
        col = row_col_info[i][1]

        # Set the x-axis title only for the last row
        title_text_x = 'Temperature ({})'.format(pychemelt_sample.temp_units_str) if row == nrows else ''

        # Set the y-axis title only for the first column
        if plot_derivative:
            title_text_y = 'Derivative' if col == 1 else ''
        else:
            title_text_y = 'Signal' if col == 1 else ''

        fig.update_xaxes(
            title_text=title_text_x,
            showgrid=axis_config.showgrid_x,
            gridwidth=axis_config.gridwidth,
            gridcolor='lightgray',
            showline=True,
            linewidth=axis_config.linewidth,
            linecolor='black',
            zeroline=False,
            tickcolor='black',
            ticks="outside",
            tickwidth=axis_config.tickwidth,
            ticklen=axis_config.ticklen,
            title_font_size=plot_config.font_size,
            tickfont_size=plot_config.font_size,
            col = col,
            row = row
        )

        fig.update_yaxes(
            title_text=title_text_y,
            showgrid=axis_config.showgrid_y,
            gridwidth=axis_config.gridwidth,
            gridcolor='lightgray',
            showline=True,
            linewidth=axis_config.linewidth,
            linecolor='black',
            zeroline=False,
            tickcolor='black',
            ticks="outside",
            tickwidth=axis_config.tickwidth,
            ticklen=axis_config.ticklen,
            title_font_size=plot_config.font_size,
            tickfont_size=plot_config.font_size,
            nticks = axis_config.n_y_axis_ticks,
            col=col,
            row=row
        )

    # Build colorbar dict using legend_config values (orientation and x/y position)
    # Choose sensible anchors depending on orientation
    _xanchor = 'center' if legend_config.color_bar_orientation == 'h' else 'left'
    _yanchor = 'top'    if legend_config.color_bar_orientation == 'h' else 'middle'

    colorbar_dict = dict(
        title=f'[Protein] ({scale})' if pychemelt_sample.oligomeric else f'[Denaturant] ({scale})',
        tickvals=[min_conc, 0.5*(min_conc + max_conc), max_conc],
        ticktext=[f"{min_conc:.2g}", f"{(min_conc + max_conc) * 0.5:.2g}", f"{max_conc:.2g}"],
        len=legend_config.color_bar_length,
        outlinewidth=1,
        ticks='outside',
        tickfont=dict(size=plot_config.font_size - 1),
        orientation=legend_config.color_bar_orientation,
        x=legend_config.color_bar_x_pos,
        y=legend_config.color_bar_y_pos,
        xanchor=_xanchor,
        yanchor=_yanchor
    )

    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode='markers',
            marker=dict(
                colorscale='Viridis',
                cmin=min_conc,
                cmax=max_conc,
                colorbar=colorbar_dict
            ),
            showlegend=False,
            hoverinfo='skip'
        ),
        row=1, col=1
    )

    subplot_title_set = set(subplot_titles)

    fig.update_annotations(
        selector=lambda ann: ann.text in subplot_title_set,
        patch=dict(font=dict(size=plot_config.font_size * 1.2))
    )

    fig = config_fig(
        fig,
        plot_config.width,
        plot_config.height,
        plot_config.type
    )

    return fig

def plot_residuals(
        pychemelt_sample,
        individual_curves=False,
        plot_config: PlotConfig = None,
        axis_config: AxisConfig = None,
        layout_config: LayoutConfig = None,
        legend_config: LegendConfig = None):

    """
    Plot the residuals (experimental - fitted) of the unfolding curves

    Parameters
    ----------

    pychemelt_sample:
        pychemelt.Sample object (must have fitted data)
    individual_curves : bool, optional
        If False (default), group all denaturant concentrations per signal in one subplot.
        If True, plot each combination of signal and denaturant concentration in separate subplots.
    plot_config : PlotConfig, optional
        Configuration for the overall plot
    axis_config : AxisConfig, optional
        Configuration for the axes
    layout_config : LayoutConfig, optional
        Configuration for the layout
    legend_config : LegendConfig, optional
        configuration for the legend

    Returns
    -------
    fig : go.Figure
        Plotly figure object with residual plots

    Raises
    ------
    ValueError
        If no fitting has been performed on the sample

    """

    # Set defaults for configuration objects
    plot_config = plot_config or PlotConfig()
    axis_config = axis_config or AxisConfig()
    layout_config = layout_config or LayoutConfig()
    legend_config = legend_config or LegendConfig()

    # Check if fittings have been done
    if pychemelt_sample.global_fit_params is None:
        raise ValueError("No fitting has been performed. Please fit the data before plotting residuals.")

    # Extract the minimum and maximum denaturation concentration
    concs = pychemelt_sample.denaturant_concentrations

    # Adjusting scale depending on highest concentration
    scale = "M"

    if np.max(concs) < 1e-1:
        concs = concs * 1e3
        scale = "mM"
    if np.max(concs) < 1e-1:
        concs = concs * 1e3
        scale = "μM"

    min_conc = np.min(concs)
    max_conc = np.max(concs)

    colors = get_colors_from_numeric_values(concs, min_conc, max_conc)

    nr_den = pychemelt_sample.nr_den
    nr_signals = pychemelt_sample.nr_signals

    if individual_curves:
        # Each combination of signal and concentration gets its own subplot
        n_subplots = nr_signals * nr_den
        
        # Set max 6 plots per row for better visibility
        nrows = n_subplots // 6 + (n_subplots % 6 > 0)

        nrows = min(nrows, n_subplots)
        
        ncols = int(np.ceil(n_subplots / nrows))
        
        # Create subplot titles: "Signal @ Concentration"
        subplot_titles = []
        for signal_name in pychemelt_sample.signal_names:
            for conc in concs:
                subplot_titles.append(f"{signal_name} @ {conc:.2f} {scale}")
        
    else:
        # Group all concentrations per signal
        n_subplots = nr_signals
        
        # Set number of rows: 2 if less than 8 plots, else 3
        nrows = 2 if n_subplots < 9 else 3
        nrows = min(nrows, n_subplots)
        
        ncols = int(np.ceil(n_subplots / nrows))
        
        subplot_titles = pychemelt_sample.signal_names

    row_arr = np.arange(1, nrows + 1)
    col_arr = np.arange(1, ncols + 1)
    # Row and column counters for subplotting
    row_col_info = combine_sequences(row_arr, col_arr)

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        shared_xaxes=True,
        shared_yaxes=False,
        vertical_spacing=layout_config.vertical_spacing,
        subplot_titles=subplot_titles)

    subplot_idx = 0

    if individual_curves:
        # Plot each curve in its own subplot
        for i in range(nr_signals):
            
            # Get experimental and fitted data for this signal
            xs = pychemelt_sample.temp_lst_expanded[i*nr_den:(i+1)*nr_den]
            ys = pychemelt_sample.signal_lst_expanded[i*nr_den:(i+1)*nr_den]
            ys_fit = pychemelt_sample.predicted_lst_multiple[i]
            
            for j, conc in enumerate(concs):
                
                row = row_col_info[subplot_idx][0]
                col = row_col_info[subplot_idx][1]
                
                color = colors[j]
                
                x = xs[j]
                y = ys[j]
                y_fit = ys_fit[j]
                
                # Calculate residuals
                residuals = y - y_fit
                
                fig.add_trace(
                    go.Scatter(
                        x=x, y=residuals, mode='markers',
                        marker=dict(size=plot_config.marker_size, color=color),
                        name=f'{conc:.2f} {scale}',
                        showlegend=False
                    ),
                    row=row, col=col
                )
                
                # Add a horizontal line at y=0 for reference
                x_min = x.min()
                x_max = x.max()
                
                fig.add_trace(
                    go.Scatter(
                        x=[x_min, x_max], y=[0, 0], mode='lines',
                        line=dict(color='gray', width=1, dash='dash'),
                        showlegend=False,
                        hoverinfo='skip'
                    ),
                    row=row, col=col
                )
                
                subplot_idx += 1
    
    else:
        # Group all concentrations per signal in one subplot
        for i in range(n_subplots):

            row = row_col_info[subplot_idx][0]
            col = row_col_info[subplot_idx][1]

            # Get experimental and fitted data
            xs = pychemelt_sample.temp_lst_expanded[i*nr_den:(i+1)*nr_den]
            ys = pychemelt_sample.signal_lst_expanded[i*nr_den:(i+1)*nr_den]
            ys_fit = pychemelt_sample.predicted_lst_multiple[i]

            for j, conc in enumerate(concs):

                color = colors[j]

                x = xs[j]
                y = ys[j]
                y_fit = ys_fit[j]

                # Calculate residuals
                residuals = y - y_fit

                fig.add_trace(
                    go.Scatter(
                        x=x, y=residuals, mode='markers',
                        marker=dict(size=plot_config.marker_size, color=color),
                        name=f'{conc:.2f} {scale}',
                        showlegend=False
                    ),
                    row=row, col=col
                )

            # Add a horizontal line at y=0 for reference
            x_min = min([xs[j].min() for j in range(len(xs))])
            x_max = max([xs[j].max() for j in range(len(xs))])
            
            fig.add_trace(
                go.Scatter(
                    x=[x_min, x_max], y=[0, 0], mode='lines',
                    line=dict(color='gray', width=1, dash='dash'),
                    showlegend=False,
                    hoverinfo='skip'
                ),
                row=row, col=col
            )

            subplot_idx += 1

    # Update subplot layout with white background and axis styling
    fig.update_layout(
        font_family="Roboto",
        font_color="black",
        plot_bgcolor='white',
        paper_bgcolor='white',
        legend=dict(font=dict(size=plot_config.font_size - 1))
    )

    for i in range(n_subplots):

        row = row_col_info[i][0]
        col = row_col_info[i][1]

        # Set the x-axis title only for the last row
        title_text_x = 'Temperature ({})'.format(pychemelt_sample.temp_units_str) if row == nrows else ''

        # Set the y-axis title only for the first column
        title_text_y = 'Residuals' if col == 1 else ''

        fig.update_xaxes(
            title_text=title_text_x,
            showgrid=axis_config.showgrid_x,
            gridwidth=axis_config.gridwidth,
            gridcolor='lightgray',
            showline=True,
            linewidth=axis_config.linewidth,
            linecolor='black',
            zeroline=False,
            tickcolor='black',
            ticks="outside",
            tickwidth=axis_config.tickwidth,
            ticklen=axis_config.ticklen,
            title_font_size=plot_config.font_size,
            tickfont_size=plot_config.font_size,
            col=col,
            row=row
        )

        fig.update_yaxes(
            title_text=title_text_y,
            showgrid=axis_config.showgrid_y,
            gridwidth=axis_config.gridwidth,
            gridcolor='lightgray',
            showline=True,
            linewidth=axis_config.linewidth,
            linecolor='black',
            zeroline=True,
            zerolinewidth=1,
            zerolinecolor='gray',
            tickcolor='black',
            ticks="outside",
            tickwidth=axis_config.tickwidth,
            ticklen=axis_config.ticklen,
            title_font_size=plot_config.font_size,
            tickfont_size=plot_config.font_size,
            nticks=axis_config.n_y_axis_ticks,
            col=col,
            row=row
        )

    # Only add colorbar if not in individual_curves mode
    if not individual_curves:
        # Build colorbar dict using legend_config values (orientation and x/y position)
        # Choose sensible anchors depending on orientation
        _xanchor = 'center' if legend_config.color_bar_orientation == 'h' else 'left'
        _yanchor = 'top'    if legend_config.color_bar_orientation == 'h' else 'middle'

        colorbar_dict = dict(
            title=f'[Protein] ({scale})' if pychemelt_sample.oligomeric else f'[Denaturant] ({scale})',
            tickvals=[min_conc, 0.5*(min_conc + max_conc), max_conc],
            ticktext=[f"{min_conc:.2g}", f"{(min_conc + max_conc) * 0.5:.2g}", f"{max_conc:.2g}"],
            len=legend_config.color_bar_length,
            outlinewidth=1,
            ticks='outside',
            tickfont=dict(size=plot_config.font_size - 1),
            orientation=legend_config.color_bar_orientation,
            x=legend_config.color_bar_x_pos,
            y=legend_config.color_bar_y_pos,
            xanchor=_xanchor,
            yanchor=_yanchor
        )

        fig.add_trace(
            go.Scatter(
                x=[None], y=[None], mode='markers',
                marker=dict(
                    colorscale='Viridis',
                    cmin=min_conc,
                    cmax=max_conc,
                    colorbar=colorbar_dict
                ),
                showlegend=False,
                hoverinfo='skip'
            ),
            row=1, col=1
        )

    subplot_title_set = set(subplot_titles)

    fig.update_annotations(
        selector=lambda ann: ann.text in subplot_title_set,
        patch=dict(font=dict(size=plot_config.font_size * 1.2))
    )

    fig = config_fig(
        fig,
        plot_config.width,
        plot_config.height,
        plot_config.type
    )

    return fig

def plot_baselines(
        pychemelt_sample,
        plot_config: PlotConfig = None,
        axis_config: AxisConfig = None,
        layout_config: LayoutConfig = None,
        legend_config: LegendConfig = None):

    """
    Plot the fitted native and unfolded baseline curves on the data

    Parameters
    ----------

    pychemelt_sample:
        pychemelt.Sample object
    plot_config : PlotConfig, optional
        Configuration for the overall plot
    axis_config : AxisConfig, optional
        Configuration for the axes
    layout_config : LayoutConfig, optional
        Configuration for the layout
    legend_config : LegendConfig, optional
        configuration for the legend

    """

    if not hasattr(pychemelt_sample, "native_baseline_type"):
        raise ValueError("Baselines not fitted yet. Run estimate_baseline_parameters() first.")

    # Set defaults for configuration objects
    plot_config = plot_config or PlotConfig()
    axis_config = axis_config or AxisConfig()
    layout_config = layout_config or LayoutConfig()
    legend_config = legend_config or LegendConfig()


    # Extract the minimum and maximum denaturation concentration
    concs = pychemelt_sample.denaturant_concentrations

    # Adjusting scale depending on highest concentration
    scale = "M"

    if np.max(concs) < 1e-1:
        concs = concs * 1e3
        scale = "mM"
    if np.max(concs) < 1e-1:
        concs = concs * 1e3
        scale = "μM"

    min_conc = np.min(concs)
    max_conc = np.max(concs)

    colors = get_colors_from_numeric_values(concs, min_conc, max_conc)

    nrows  = pychemelt_sample.nr_signals

    subplot_titles = [[title + ' - Native Baseline' , title + ' - Unfolded Baseline'] for title in pychemelt_sample.signal_names]

    subplot_titles = np.array(subplot_titles).flatten()

    fig = make_subplots(
        rows=nrows,
        cols=2,
        shared_xaxes=True,
        shared_yaxes=False,
        vertical_spacing=layout_config.vertical_spacing,
        subplot_titles=subplot_titles)

    subplot_idx = 1

    for i in range(nrows):

        row = subplot_idx

        # Full dataset if no fittings were done
        xs = pychemelt_sample.temp_lst_multiple[i]
        ys = pychemelt_sample.signal_lst_multiple[i]

        # Setting the correct temperature frame for the modeling
        temperature_K_ref = shift_temperature(np.array(xs))

        # Getting the fitting windows
        fitting_window_end_native = np.array(xs).min() +  pychemelt_sample.window_range_native
        fitting_window_start_unfolded = np.array(xs).max() - pychemelt_sample.window_range_unfolded

        #Getting the fitted parameters and adjusting them

        if pychemelt_sample.oligomeric:
            a_native = pychemelt_sample.first_param_Ns_per_signal[i] * pychemelt_sample.oligomer_concentrations
            b_native = pychemelt_sample.second_param_Ns_per_signal[i] * pychemelt_sample.oligomer_concentrations if pychemelt_sample.native_baseline_type in ['linear', 'quadratic', 'exponential'] else []
            c_native = pychemelt_sample.third_param_Ns_per_signal[
                           i] * pychemelt_sample.denaturant_concentrations if pychemelt_sample.native_baseline_type == 'quadratic' else \
            pychemelt_sample.third_param_Ns_per_signal[i]
        else:
            a_native = pychemelt_sample.first_param_Ns_per_signal[i]
            b_native = pychemelt_sample.second_param_Ns_per_signal[i]
            c_native = pychemelt_sample.third_param_Ns_per_signal[i]


        if pychemelt_sample.oligomeric:
            a_unfolded = pychemelt_sample.first_param_Us_per_signal[i] * pychemelt_sample.oligomer_concentrations
            b_unfolded = pychemelt_sample.second_param_Us_per_signal[i] * pychemelt_sample.oligomer_concentrations if pychemelt_sample.unfolded_baseline_type in ['linear', 'quadratic', 'exponential'] else []
            c_unfolded = pychemelt_sample.third_param_Us_per_signal[
                             i] * pychemelt_sample.oligomer_concentrations if pychemelt_sample.unfolded_baseline_type == 'quadratic' else \
            pychemelt_sample.third_param_Us_per_signal[i]

        else:
            a_unfolded = pychemelt_sample.first_param_Us_per_signal[i]
            b_unfolded = pychemelt_sample.second_param_Us_per_signal[i]
            c_unfolded = pychemelt_sample.third_param_Us_per_signal[i]

        #Modeling the baselines
        ys_native = model_baselines(temperature_K_ref, np.array(a_native)[:,None], np.array(b_native)[:,None], np.array(c_native)[:,None], kind=pychemelt_sample.native_baseline_type)
        ys_unfolded = model_baselines(temperature_K_ref, np.array(a_unfolded)[:,None], np.array(b_unfolded)[:,None], np.array(c_unfolded)[:,None], kind=pychemelt_sample.unfolded_baseline_type)

        # Correction for number of subunits
        if pychemelt_sample.oligomeric:
            ys_unfolded = ys_unfolded * oligomer_number(pychemelt_sample.model)

        for j,conc in enumerate(concs):

            color = colors[j]

            x = xs[j]
            y = ys[j]

            # native baseline

            #data
            fig.add_trace(
                go.Scatter(
                    x=x, y=y, mode='markers',
                    marker=dict(size=plot_config.marker_size, color=color),
                    name=f'{conc:.2f} {scale}',
                    showlegend=False
                ),
                row=row, col=1
            )

            # Baseline
            ys_native_j = ys_native[j]

            fig.add_trace(
                go.Scatter(
                    x=x, y=ys_native_j, mode='lines',
                    line=dict(color='black', width=plot_config.line_width),
                    showlegend=False,
                    hoverinfo='skip',
                    hovertemplate=None
                ),
                row=row, col=1
            )

            # Fitting window
            fig.add_vline(
                x=fitting_window_end_native,
                line_width=plot_config.line_width,
                line_dash="dash",
                line_color="red",
                row=row, col=1
            )

            fig.add_vline(
                x=np.array(xs).min(),
                line_width=plot_config.line_width,
                line_dash="dash",
                line_color="red",
                row=row, col=1
            )

            # unfolded baseline

            #data

            fig.add_trace(
                go.Scatter(
                    x=x, y=y, mode='markers',
                    marker=dict(size=plot_config.marker_size, color=color),
                    name=f'{conc:.2f} {scale}',
                    showlegend=False
                ),
                row=row, col=2
            )

            # Fitted baseline
            ys_unfolded_j = ys_unfolded[j]

            fig.add_trace(
                go.Scatter(
                    x=x, y=ys_unfolded_j, mode='lines',
                    line=dict(color='black', width=plot_config.line_width),
                    showlegend=False,
                    hoverinfo='skip',
                    hovertemplate=None
                ),
                row=row, col=2
            )

            #Fitting window

            fig.add_vline(
                x=fitting_window_start_unfolded,
                line_width=plot_config.line_width,
                line_dash="dash",
                line_color="red",
                row=row, col=2
            )

            fig.add_vline(
                x=np.array(xs).max(),
                line_width=plot_config.line_width,
                line_dash="dash",
                line_color="red",
                row=row, col=2
            )

        subplot_idx += 1

    # Update subplot layout with white background and axis styling
    fig.update_layout(
        font_family="Roboto",
        font_color="black",
        plot_bgcolor='white',
        paper_bgcolor='white',
        legend=dict(font=dict(size=plot_config.font_size - 1))
    )

    subplot_idx = 1

    for i in range(nrows):

        row = subplot_idx

        # Set the x-axis title only for the last row
        title_text_x = 'Temperature ({})'.format(pychemelt_sample.temp_units_str) if row == nrows else ''

        for col in range(1, 3):
            # Set the y-axis title only for the first column

            title_text_y = 'Signal' if col == 1 else ''

            fig.update_xaxes(
                title_text=title_text_x,
                showgrid=axis_config.showgrid_x,
                gridwidth=axis_config.gridwidth,
                gridcolor='lightgray',
                showline=True,
                linewidth=axis_config.linewidth,
                linecolor='black',
                zeroline=False,
                tickcolor='black',
                ticks="outside",
                tickwidth=axis_config.tickwidth,
                ticklen=axis_config.ticklen,
                title_font_size=plot_config.font_size,
                tickfont_size=plot_config.font_size,
                col = col,
                row = row
            )

            fig.update_yaxes(
                title_text=title_text_y,
                showgrid=axis_config.showgrid_y,
                gridwidth=axis_config.gridwidth,
                gridcolor='lightgray',
                showline=True,
                linewidth=axis_config.linewidth,
                linecolor='black',
                zeroline=False,
                tickcolor='black',
                ticks="outside",
                tickwidth=axis_config.tickwidth,
                ticklen=axis_config.ticklen,
                title_font_size=plot_config.font_size,
                tickfont_size=plot_config.font_size,
                nticks = axis_config.n_y_axis_ticks,
                col=col,
                row=row
            )



        subplot_idx += 1

    # Build colorbar dict using legend_config values (orientation and x/y position)
    # Choose sensible anchors depending on orientation
    _xanchor = 'center' if legend_config.color_bar_orientation == 'h' else 'left'
    _yanchor = 'top'    if legend_config.color_bar_orientation == 'h' else 'middle'

    colorbar_dict = dict(
        title=f'[Protein] ({scale})' if pychemelt_sample.oligomeric else f'[Denaturant] ({scale})',
        tickvals=[min_conc, 0.5*(min_conc + max_conc), max_conc],
        ticktext=[f"{min_conc:.2g}", f"{(min_conc + max_conc) * 0.5:.2g}", f"{max_conc:.2g}"],
        len=legend_config.color_bar_length,
        outlinewidth=1,
        ticks='outside',
        tickfont=dict(size=plot_config.font_size - 1),
        orientation=legend_config.color_bar_orientation,
        x=legend_config.color_bar_x_pos,
        y=legend_config.color_bar_y_pos,
        xanchor=_xanchor,
        yanchor=_yanchor
    )

    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode='markers',
            marker=dict(
                colorscale='Viridis',
                cmin=min_conc,
                cmax=max_conc,
                colorbar=colorbar_dict
            ),
            showlegend=False,
            hoverinfo='skip'
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color="red", width=plot_config.line_width, dash="dash"),
            name="Fitting window boundaries",
            showlegend=True
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color="black", width=plot_config.line_width),
            name="Fitted Baselines",
            showlegend=True
        ),
        row=1, col=1
    )

    subplot_title_set = set(subplot_titles)

    fig.update_annotations(
        selector=lambda ann: ann.text in subplot_title_set,
        patch=dict(font=dict(size=plot_config.font_size * 1.2))
    )

    fig = config_fig(
        fig,
        plot_config.width,
        plot_config.height,
        plot_config.type
    )

    return fig