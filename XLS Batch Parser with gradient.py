import re
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import configparser
import glob
import math

# --- CONFIGURATION & SETUP ---

def get_config(script_dir):
    """Reads settings from config_xls_batch.ini."""
    config = configparser.ConfigParser()
    config_path = os.path.join(script_dir, 'config_xls_batch_gradient.ini')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at '{config_path}'. Please create it.")
    config.read(config_path)
    return config

# --- DATA PROCESSING ---

def find_file(directory, identifier):
    """Finds a file in a directory that contains a specific identifier."""
    search_pattern = os.path.join(directory, f"*{identifier}*.xls*")
    files = glob.glob(search_pattern)
    if not files:
        print(f"    - No file with identifier '{identifier}' found in '{directory}'. Skipping.")
        return None
    if len(files) > 1:
        print(f"    ⚠️ Warning: Multiple files found for identifier '{identifier}'. Using the first one: {files[0]}")
    return files[0]

def get_deck_from_header(header):
    """
    Extracts the deck/component name from a header like 'BD.1' or 'VD01.1234'.
    """
    header_str = str(header).strip()
    if '.' in header_str:
        return header_str.split('.')[0]
    return None

def process_component_file(filepath):
    """
    Reads a single .xls file (one component), averages all its nodes, and returns a DataFrame.
    Handles interleaved (Time, Data, Time, Data...) columns.
    """
    print(f"  - Processing file: '{os.path.basename(filepath)}'...")
    df = None
    try:
        df = pd.read_excel(filepath, engine='xlrd')
        print(f"    ✅ Successfully read as a binary Excel (.xls) file.")
    except Exception:
        print(f"    ⚠️ Could not read as binary Excel. Attempting to read as HTML table...")
        try:
            dfs = pd.read_html(filepath, header=0)
            df = dfs[0]
            print(f"    ✅ Successfully read as an HTML table using the first row as header.")
        except Exception:
            print(f"    ⚠️ Could not read as HTML. Attempting to read as a text file (TSV/CSV)...")
            try:
                df = pd.read_csv(filepath, sep='\t', encoding='utf-16le', header=0)
                print(f"    ✅ Successfully read as a UTF-16 LE text file.")
            except Exception as csv_error:
                print(f"    ❌ Failed to read file in all supported formats. Final error: {csv_error}")
                return None

    if df is None or df.empty:
        return None

    print("    - Filtering for primary time and data columns...")
    time_column = df.iloc[:, [0]]
    
    # Identify all data columns (anything with a '.' and not starting with 'Time')
    data_columns_to_keep = [
        col for col in df.columns 
        if '.' in str(col) and not str(col).strip().startswith('Time')
    ]
    
    if not data_columns_to_keep:
        print(f"    ⚠️ Warning: No data columns containing a '.' were found in '{os.path.basename(filepath)}'.")
        print(f"    - Raw columns found: {df.columns.tolist()}")
        return pd.DataFrame()

    df = pd.concat([time_column, df[data_columns_to_keep]], axis=1)

    df.rename(columns={df.columns[0]: 'Time (s)'}, inplace=True)
    df['Time (s)'] = pd.to_numeric(df['Time (s)'], errors='coerce')
    df.dropna(subset=['Time (s)'], inplace=True)
    
    if df.empty:
        print(f"    ⚠️ Warning: No rows with valid numeric time data were found.")
        return pd.DataFrame()

    df['Time (min)'] = df['Time (s)'] / 60.0

    # Melt all data columns into a single 'Temperature' column
    id_vars = ['Time (s)', 'Time (min)']
    value_vars = [col for col in df.columns if col not in id_vars]
    melted_df = df.melt(id_vars=id_vars, value_vars=value_vars, var_name='Node', value_name='Temperature')

    melted_df['Temperature'] = pd.to_numeric(melted_df['Temperature'], errors='coerce')
    melted_df.dropna(subset=['Temperature'], inplace=True)

    if melted_df.empty:
        print(f"    ⚠️ Warning: No valid numeric temperature data found after processing.")
        return pd.DataFrame()
        
    # Group by time and calculate Min/Max/Avg across all nodes in this file
    component_df = melted_df.groupby(['Time (s)', 'Time (min)'])['Temperature'].agg(
        Min_Temp='min',
        Max_Temp='max',
        Avg_Temp='mean'
    ).reset_index()
    
    # --- THIS IS THE FIX ---
    # Calculate the 'Gradient' column which was missing before.
    component_df['Gradient'] = component_df['Max_Temp'] - component_df['Min_Temp']
    # --- END FIX ---
    
    return component_df

# --- PLOTTING FUNCTIONS ---

def get_style(config, key, is_zoomed_plot=False):
    """Helper to get a style setting, checking for a last-orbit override first."""
    if is_zoomed_plot and config.has_option('LAST_ORBITS_PLOT_SETTINGS', key):
        return config['LAST_ORBITS_PLOT_SETTINGS'].get(key)
    return config['GENERAL_PLOT_SETTINGS'].get(key)

def setup_plot(config):
    gs = config['GENERAL_PLOT_SETTINGS']
    plt.rcParams['font.family'] = gs.get('font_family', 'Arial')
    fig, ax = plt.subplots(figsize=(gs.getfloat('figure_width'), gs.getfloat('figure_height')))
    ax.grid(True, which='both', color='lightgray', linestyle='--', linewidth=0.75)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_edgecolor('black')
    return fig, ax

def style_plot(ax, config, title, data_min_temp, data_max_temp, custom_xlim, is_zoomed_plot=False):
    gs = config['GENERAL_PLOT_SETTINGS']
    
    ax.set_title(title, fontsize=gs.getint('title_fontsize'), fontweight=get_style(config, 'title_fontweight', is_zoomed_plot))
    ax.set_xlabel('Time (minutes)', fontsize=gs.getint('axis_label_fontsize'), fontweight=get_style(config, 'axis_label_fontweight', is_zoomed_plot))
    ax.set_ylabel('Temperature (°C)', fontsize=gs.getint('axis_label_fontsize'), fontweight=get_style(config, 'axis_label_fontweight', is_zoomed_plot))
    
    ax.tick_params(axis='both', which='major', labelsize=gs.getint('axis_number_fontsize'))
    
    if is_zoomed_plot:
        ax.tick_params(axis='x', rotation=90) # CHANGED: Horizontal labels to Vertical
        # Apply the x-axis tick interval for zoomed plots
        x_tick_interval = config['LAST_ORBITS_PLOT_SETTINGS'].getfloat('last_orbits_x_tick_interval')
        ax.xaxis.set_major_locator(mticker.MultipleLocator(x_tick_interval))

        if pd.notna(data_min_temp) and pd.notna(data_max_temp):
            data_range = data_max_temp - data_min_temp
            margin = max(data_range * 0.2, 1.0)
            ymin = data_min_temp - margin
            ymax = data_max_temp + margin
            ax.set_ylim(ymin, ymax)
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=6, prune='both'))
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
    else:
        ax.tick_params(axis='x', rotation=90) # Vertical labels for full plots
        # Apply the x-axis tick interval for full-profile plots
        ax.xaxis.set_major_locator(mticker.MultipleLocator(gs.getfloat('full_profile_x_tick_interval')))
        ax.yaxis.set_major_locator(mticker.MultipleLocator(gs.getfloat('y_tick_interval')))
        y_range_str = gs.get('y_axis_range', 'auto')
        if y_range_str.lower() != 'auto' and data_min_temp is not None:
            y_min_pref, y_max_pref = map(float, y_range_str.split(','))
            if data_min_temp >= y_min_pref and data_max_temp <= y_max_pref:
                ax.set_ylim(y_min_pref, y_max_pref)
    
    for label in (ax.get_xticklabels() + ax.get_yticklabels()):
        label.set_fontweight(get_style(config, 'axis_number_fontweight', is_zoomed_plot))
    
    ax.set_xlim(custom_xlim)

def plot_consolidated(deck_df, deck_name, config, output_dir, time_range, title_format, filename_suffix="", is_zoomed_plot=False):
    fig, ax = setup_plot(config)
    gs = config['GENERAL_PLOT_SETTINGS']
    colors = cycle(gs.get('color_cycle').replace(' ', '').split(','))
    
    start, end = time_range
    plotting_df = deck_df[(deck_df['Time (min)'] >= start) & (deck_df['Time (min)'] <= end)].copy()
    
    if plotting_df.empty:
        print(f"  ⚠️ Skipped consolidated plot for Deck {deck_name}: No data in time range.")
        plt.close(fig)
        return

    for component in plotting_df['Component'].unique():
        component_df = plotting_df[plotting_df['Component'] == component]
        label = component.replace('_', ' ')
        ax.plot(component_df['Time (min)'], component_df['Avg_Temp'], label=label, color=next(colors), linewidth=gs.getfloat('line_thickness'))
    
    data_min = plotting_df['Avg_Temp'].min()
    data_max = plotting_df['Avg_Temp'].max()
    title = title_format.format(deck=deck_name)
    style_plot(ax, config, title, data_min, data_max, custom_xlim=time_range, is_zoomed_plot=is_zoomed_plot)
    
    legend = ax.legend(title='Package', fontsize=gs.getint('legend_fontsize'), title_fontsize=gs.getint('legend_title_fontsize'), loc='upper right')
    plt.setp(legend.get_texts(), fontweight=get_style(config, 'legend_fontweight', is_zoomed_plot))
    plt.setp(legend.get_title(), fontweight=get_style(config, 'legend_title_fontweight', is_zoomed_plot))
    legend.get_frame().set_alpha(1.0)
    plt.savefig(os.path.join(output_dir, f"Consolidated_{deck_name}{filename_suffix}.png"), dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✔️ Saved consolidated plot for Deck {deck_name}{filename_suffix}")

def plot_individual(df, component_name, config, output_dir, time_range, title_format, filename_suffix="", avg_only=False, is_zoomed_plot=False):
    fig, ax = setup_plot(config)
    gs = config['GENERAL_PLOT_SETTINGS']
    
    start, end = time_range
    plotting_df = df[(df['Time (min)'] >= start) & (df['Time (min)'] <= end)]
    
    if plotting_df.empty:
        plt.close(fig)
        return
    
    if avg_only:
        ax.plot(plotting_df['Time (min)'], plotting_df['Avg_Temp'], color='blue', linewidth=gs.getfloat('line_thickness'))
        data_min, data_max = plotting_df['Avg_Temp'].min(), plotting_df['Avg_Temp'].max()
        filename_suffix += "_AvgOnly"
    else:
        ax.plot(plotting_df['Time (min)'], plotting_df['Max_Temp'], label='Max Temp', color='red', linewidth=gs.getfloat('line_thickness'))
        ax.plot(plotting_df['Time (min)'], plotting_df['Avg_Temp'], label='Avg Temp', color='green', linewidth=gs.getfloat('line_thickness'))
        ax.plot(plotting_df['Time (min)'], plotting_df['Min_Temp'], label='Min Temp', color='blue', linewidth=gs.getfloat('line_thickness'))
        data_min, data_max = plotting_df['Min_Temp'].min(), plotting_df['Max_Temp'].max()

    title = title_format.format(component=component_name) # Use exact filename case
    style_plot(ax, config, title, data_min, data_max, custom_xlim=time_range, is_zoomed_plot=is_zoomed_plot)
    
    if not avg_only:
        legend = ax.legend(fontsize=gs.getint('legend_fontsize'), loc='upper right')
        plt.setp(legend.get_texts(), fontweight=get_style(config, 'legend_fontweight', is_zoomed_plot))
        legend.get_frame().set_alpha(1.0)
    
    filename = f"Profile_{component_name}{filename_suffix}.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"    ✔️ Saved profile plot: {filename}")

def plot_individual_gradient(df, component_name, config, output_dir, time_range, title_format, filename_suffix="", is_zoomed_plot=False):
    """
    Creates and saves a plot for a single component's temperature gradient (Max - Min).
    """
    fig, ax = setup_plot(config)
    gs = config['GENERAL_PLOT_SETTINGS']
    grad_config = config['GRADIENT_PLOT_SETTINGS']
    
    start, end = time_range
    plotting_df = df[(df['Time (min)'] >= start) & (df['Time (min)'] <= end)]
    
    if plotting_df.empty:
        plt.close(fig)
        return
    
    ax.plot(plotting_df['Time (min)'], plotting_df['Gradient'], color=grad_config.get('line_color', 'purple'), linewidth=gs.getfloat('line_thickness'))
    data_min, data_max = plotting_df['Gradient'].min(), plotting_df['Gradient'].max()
    filename_suffix += "_Gradient"

    title = title_format.format(component=component_name) # Use exact filename case
    
    # Style the plot, but override the Y-axis label
    style_plot(ax, config, title, data_min, data_max, custom_xlim=time_range, is_zoomed_plot=is_zoomed_plot)
    ax.set_ylabel('Temperature Gradient (°C)', fontsize=gs.getint('axis_label_fontsize'), fontweight=get_style(config, 'axis_label_fontweight', is_zoomed_plot))

    filename = f"Profile_{component_name}{filename_suffix}.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"    ✔️ Saved gradient plot: {filename}")

# --- SUMMARY FUNCTIONS ---
def generate_last_orbit_summary(df, config, script_dir):
    if not config.has_section('LAST_ORBIT_SUMMARY') or not config['LAST_ORBIT_SUMMARY'].getboolean('generate_summary'): return
    print("📊 Generating Last Orbit Summary Report...")
    los_config, tr_config = config['LAST_ORBIT_SUMMARY'], config['TIME_RANGES']
    start, end = map(float, tr_config.get('last_orbits_minutes').split(','))
    summary_df = df[(df['Time (min)'] >= start) & (df['Time (min)'] <= end)]
    if summary_df.empty: return
    summary_agg = summary_df.groupby(['Deck', 'Component']).agg(Overall_Min_Temp=('Min_Temp', 'min'), Overall_Max_Temp=('Max_Temp', 'max'), Overall_Avg_Temp=('Avg_Temp', 'mean')).reset_index()
    summary_path = os.path.join(script_dir, los_config.get('summary_filename'))
    summary_agg.to_csv(summary_path, index=False, float_format='%.2f')
    print(f"  ✔️ Last Orbit Summary report saved to '{summary_path}'.")

def generate_component_summary(df, config, script_dir):
    """
    Generates a time-series summary of the min, max, avg, and gradient temperature for each COMPONENT.
    """
    if not config.has_section('COMPONENT_SUMMARY') or not config['COMPONENT_SUMMARY'].getboolean('generate_summary'): return
    print("📊 Generating Component-Level Time-Series Summary Report...")
    cs_config = config['COMPONENT_SUMMARY']
    
    # Select the relevant columns
    summary_df = df[['Time (min)', 'Deck', 'Component', 'Max_Temp', 'Min_Temp', 'Avg_Temp', 'Gradient']]

    # Melt the DataFrame to make 'Statistic' a column
    melted_summary = summary_df.melt(
        id_vars=['Time (min)', 'Deck', 'Component'], 
        value_vars=['Max_Temp', 'Min_Temp', 'Avg_Temp', 'Gradient'], 
        var_name='Statistic', 
        value_name='Value'
    )
    
    # Enforce the desired order for the Statistic level
    stat_order = ['Max_Temp', 'Min_Temp', 'Avg_Temp', 'Gradient']
    melted_summary['Statistic'] = pd.Categorical(melted_summary['Statistic'], categories=stat_order, ordered=True)
    
    # Sort by Deck, Component, and the new Statistic order
    melted_summary = melted_summary.sort_values(['Deck', 'Component', 'Statistic'])
    
    # Pivot the table to create the multi-level column structure
    time_series_summary = melted_summary.pivot_table(
        index='Time (min)', 
        columns=['Deck', 'Component', 'Statistic'], 
        values='Value'
    )
    
    # Reset the index to make 'Time (min)' a regular column
    time_series_summary.reset_index(inplace=True)

    summary_path = os.path.join(script_dir, cs_config.get('summary_filename'))
    # Save to CSV. Pandas handles multi-level headers correctly.
    time_series_summary.to_csv(summary_path, index=False, float_format='%.2f')
    print(f"  ✔️ Component-Level Time-Series Summary report saved to '{summary_path}'.")


def generate_avg_temp_summary(df, config, script_dir):
    if not config.has_section('AVG_TEMP_SUMMARY') or not config['AVG_TEMP_SUMMARY'].getboolean('generate_summary'): return
    print("📊 Generating Min/Max of Average Temperature Summary Report...")
    ats_config, tr_config = config['AVG_TEMP_SUMMARY'], config['TIME_RANGES']
    start, end = map(float, tr_config.get('last_orbits_minutes').split(','))
    summary_df = df[(df['Time (min)'] >= start) & (df['Time (min)'] <= end)]
    if summary_df.empty: return
    summary_agg = summary_df.groupby(['Deck', 'Component']).agg(Min_of_Avg_Temp=('Avg_Temp', 'min'), Max_of_Avg_Temp=('Avg_Temp', 'max')).reset_index()
    summary_path = os.path.join(script_dir, ats_config.get('summary_filename'))
    summary_agg.to_csv(summary_path, index=False, float_format='%.2f')
    print(f"  ✔️ Min/Max of Average Temperature Summary report saved to '{summary_path}'.")

# --- MAIN EXECUTION ---
def main():
    """Main function to find subfolders and run the heat load analysis on each one."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        config = get_config(script_dir)
        inp, pt, fs, tr, ts = config['INPUT'], config['PLOT_TYPES'], config['FOLDER_SETTINGS'], config['TIME_RANGES'], config['TITLE_SETTINGS']
        grad_config = config['GRADIENT_PLOT_SETTINGS']
        
        main_data_folder = os.path.join(script_dir, inp.get('root_data_folder'))
        
        # Find all subdirectories, but skip hidden ones (like .git)
        subfolders = [f.path for f in os.scandir(main_data_folder) if f.is_dir() and not f.name.startswith('.')]

        if not subfolders:
            raise FileNotFoundError(f"No valid data subfolders found in '{main_data_folder}'.")

        print(f"Found {len(subfolders)} subfolders to process.")
        
        master_df_list = []

        for subfolder_path in subfolders:
            print(f"\n--- Processing Deck Folder: {os.path.basename(subfolder_path)} ---")
            deck_name = os.path.basename(subfolder_path)
            
            xls_files = glob.glob(os.path.join(subfolder_path, "*.xls*"))
            
            if not xls_files:
                print("  - No .xls or .xlsx files found in this folder. Skipping.")
                continue

            folder_paths = {k: os.path.join(subfolder_path, v) for k, v in fs.items()}
            for path in folder_paths.values(): os.makedirs(path, exist_ok=True)
            
            deck_data_list = []
            for xls_filepath in xls_files:
                component_name = os.path.splitext(os.path.basename(xls_filepath))[0]
                component_df = process_component_file(xls_filepath)
                
                if component_df is None or component_df.empty:
                    print(f"    - No data processed for file: {os.path.basename(xls_filepath)}")
                    continue
                
                component_df['Deck'] = deck_name
                component_df['Component'] = component_name
                deck_data_list.append(component_df)
                
            if not deck_data_list:
                print("  - No valid component data processed for this deck.")
                continue
                
            deck_df = pd.concat(deck_data_list, ignore_index=True)
            master_df_list.append(deck_df)
            
            print("\n  📈 Generating plots for this deck...")
            
            # Generate Consolidated Plots for this deck
            if pt.getboolean('generate_consolidated_deck_plots'):
                time_range = tuple(map(float, tr.get('full_profile_minutes').split(',')))
                plot_consolidated(deck_df, deck_name, config, folder_paths['consolidated_folder'], time_range, ts.get('consolidated_title'))

            if pt.getboolean('generate_last_orbits_consolidated_plots'):
                time_range = tuple(map(float, tr.get('last_orbits_minutes').split(',')))
                plot_consolidated(deck_df, deck_name, config, folder_paths['last_orbits_consolidated_folder'], time_range, ts.get('last_orbits_consolidated_title'), "_LastOrbits", is_zoomed_plot=True)

            # Generate Individual Plots for each component in this deck
            for component_name in deck_df['Component'].unique():
                component_df_single = deck_df[deck_df['Component'] == component_name]
                
                if pt.getboolean('generate_full_profile_plots'):
                    time_range = tuple(map(float, tr.get('full_profile_minutes').split(',')))
                    plot_individual(component_df_single, component_name, config, folder_paths['full_profile_folder'], time_range, ts.get('full_profile_title'))
                    plot_individual(component_df_single, component_name, config, folder_paths['full_profile_avg_only_folder'], time_range, ts.get('full_profile_avg_only_title'), avg_only=True)

                if pt.getboolean('generate_last_days_plots'):
                    time_range = tuple(map(float, tr.get('last_days_minutes').split(',')))
                    plot_individual(component_df_single, component_name, config, folder_paths['last_days_folder'], time_range, ts.get('last_days_title'), "_LastDays", is_zoomed_plot=True)
                    plot_individual(component_df_single, component_name, config, folder_paths['last_days_avg_only_folder'], time_range, ts.get('last_days_avg_only_title'), "_LastDays", avg_only=True, is_zoomed_plot=True)
                
                if pt.getboolean('generate_last_orbits_individual_plots'):
                    time_range = tuple(map(float, tr.get('last_orbits_minutes').split(',')))
                    plot_individual(component_df_single, component_name, config, folder_paths['last_orbits_individual_folder'], time_range, ts.get('last_orbits_individual_title'), "_LastOrbits", is_zoomed_plot=True)
                    plot_individual(component_df_single, component_name, config, folder_paths['last_orbits_individual_avg_folder'], time_range, ts.get('last_orbits_individual_avg_title'), "_LastOrbits", avg_only=True, is_zoomed_plot=True)
                
                # --- UPDATED: Gradient Plotting (No deck check) ---
                if pt.getboolean('generate_gradient_plots'):
                    print(f"    - Generating gradient plots for {component_name}...")
                    if pt.getboolean('generate_full_profile_plots'):
                        time_range = tuple(map(float, tr.get('full_profile_minutes').split(',')))
                        plot_individual_gradient(component_df_single, component_name, config, folder_paths['full_profile_gradient_folder'], time_range, ts.get('full_profile_gradient_title'))

                    if pt.getboolean('generate_last_days_plots'):
                        time_range = tuple(map(float, tr.get('last_days_minutes').split(',')))
                        plot_individual_gradient(component_df_single, component_name, config, folder_paths['last_days_gradient_folder'], time_range, ts.get('last_days_gradient_title'), "_LastDays", is_zoomed_plot=True)
                    
                    if pt.getboolean('generate_last_orbits_individual_plots'):
                        time_range = tuple(map(float, tr.get('last_orbits_minutes').split(',')))
                        plot_individual_gradient(component_df_single, component_name, config, folder_paths['last_orbits_gradient_folder'], time_range, ts.get('last_orbits_gradient_title'), "_LastOrbits", is_zoomed_plot=True)

        # After processing all folders, create the master DataFrame and generate summaries
        if not master_df_list:
            raise ValueError("No data was processed from any subfolder.")
            
        df = pd.concat(master_df_list, ignore_index=True)
        df = df.sort_values(by=['Deck', 'Component', 'Time (min)']).reset_index(drop=True)

        print("\n📊 Generating final summary reports...")
        generate_last_orbit_summary(df, config, script_dir)
        generate_component_summary(df, config, script_dir)
        generate_avg_temp_summary(df, config, script_dir)

        print("\n🎉 All done! Check the individual subfolders for output files and the root folder for summaries.")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

