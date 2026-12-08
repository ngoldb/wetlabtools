"""
Module to plot any kind of chromatogram from FPLC (IMAC, SEC, ...)
"""

# general
import io
import os
import re
import math
import struct
import tarfile
import zipfile
import fnmatch
import warnings
import xml.etree.ElementTree as ET

# Data handling and plotting
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Bokeh
import bokeh.io
import bokeh.layouts
import bokeh.models
import bokeh.plotting

notebook_url = 'localhost:8888'
bokeh.io.output_notebook()



def import_fplc(fplc_data: str, chromatogram: str = 'Chrom.1') -> pd.DataFrame:
    """
    fplc_data: str, path to an exported Äkta / UNICORN run. Supported formats:
        - UNICORN csv export (tab separated, UTF-16 or UTF-8)
        - UNICORN 6+ result file (zip archive, *.zip or *.Result)
    chromatogram: str, name of the chromatogram to read from a result file
        (ignored for csv exports)

    Function to load FPLC data. Will return a Data Frame with a two level
    column index (curve name, unit), e.g. ('UV 1_280', 'ml'), ('UV 1_280', 'mAU').
    Event curves (fractions, injection, run log) are returned as
    (name, 'ml') and (name, <event type>) columns, e.g. ('Fraction', 'Fraction').
    Volumes are relative to the injection (injection at 0 ml), as in the csv
    export. Result files store volumes from the method start, so they are
    shifted by the volume of the first injection (as Unicorn does).

    Exported UNICORN folders (*.UFol) contain several results and are read
    with import_fplc_folder().
    """

    with open(fplc_data, 'rb') as file:
        magic = file.read(4)

    if magic.startswith(b'PK\x03\x04'):
        with zipfile.ZipFile(fplc_data) as result:
            return _read_unicorn_result(result, chromatogram)

    if tarfile.is_tarfile(fplc_data):
        raise ValueError(f'{fplc_data} is an exported UNICORN folder, use import_fplc_folder() to read it')

    return _read_unicorn_csv(fplc_data)



def import_fplc_folder(fplc_folder: str, chromatogram: str = 'Chrom.1') -> dict:
    """
    fplc_folder: str, path to an exported UNICORN folder (*.UFol)
    chromatogram: str, name of the chromatogram to read from each result

    Function to load all results of an exported UNICORN folder. Will return a
    dictionary {result name: Data Frame}, the Data Frames are formatted as
    returned by import_fplc().
    """

    results = {}
    with tarfile.open(fplc_folder) as folder:
        for member in folder.getmembers():
            if not (member.isfile() and member.name.endswith('.Result')):
                continue
            # <result name>.<UNICORN id>.Result
            name = re.sub(r'\.\d+\.Result$', '', os.path.basename(member.name))
            with zipfile.ZipFile(io.BytesIO(folder.extractfile(member).read())) as result:
                results[name] = _read_unicorn_result(result, chromatogram)

    return results



def _read_unicorn_csv(fplc_data: str) -> pd.DataFrame:
    """Read a UNICORN csv export (row 1: curve names, row 2: units, then data)"""

    with open(fplc_data, 'rb') as file:
        raw = file.read()
    encoding = 'utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
    lines = raw.decode(encoding).splitlines()

    # every curve occupies two columns (x and y) but is only named once
    names = [entry for entry in lines[1].split('\t') if entry.strip()]
    units = lines[2].split('\t')[:2 * len(names)]
    columns = pd.MultiIndex.from_arrays([[name for name in names for _ in range(2)], units])

    data = pd.read_csv(io.StringIO('\n'.join(lines[3:])),
                       sep='\t',
                       header=None,
                       usecols=range(len(columns))
                       )
    data.columns = columns

    return data



def _read_unicorn_result(result: zipfile.ZipFile, chromatogram: str = 'Chrom.1') -> pd.DataFrame:
    """Read one chromatogram of an opened UNICORN 6+ result file"""

    xml_file = f'{chromatogram}.Xml'
    if xml_file not in result.namelist():
        available = [name[:-4] for name in result.namelist() if name.endswith('.Xml')]
        raise ValueError(f'Chromatogram {chromatogram} not found, available: {available}')
    root = ET.fromstring(result.read(xml_file))

    columns, series = [], []

    # continuous curves (UV, conductivity, pressure, ...): stored in nested
    # zip archives holding the volumes and amplitudes as binary arrays
    for curve in root.iter('Curve'):
        points = curve.findall('CurvePoints/CurvePoint')
        if not points:
            continue
        full_res = [p for p in points if p.findtext('IsFullResolution') == 'true']
        curve_file = (full_res or points)[0].findtext('BinaryCurvePointsFileName')
        name = curve.findtext('Name')

        try:
            with _open_padded_zip(result.read(curve_file)) as curve_data:
                amplitudes = _read_net_array(curve_data.read('CoordinateData.Amplitudes'))
                if 'CoordinateData.Volumes' in curve_data.namelist():
                    volumes = _read_net_array(curve_data.read('CoordinateData.Volumes'))
                else:
                    # derived curves (e.g. baseline corrected UV) are stored on an equidistant volume axis
                    start = float(curve.findtext('DistanceToStartPoint'))
                    step = float(curve.findtext('DistanceBetweenPoints'))
                    volumes = start + step * np.arange(len(amplitudes))
        except (zipfile.BadZipFile, KeyError, ValueError, TypeError) as error:
            warnings.warn(f'Skipping unreadable curve {name} ({curve_file}): {error}')
            continue

        columns += [(name, curve.findtext('VolumeUnit') or ''), (name, curve.findtext('AmplitudeUnit') or '')]
        series += [pd.Series(volumes), pd.Series(amplitudes)]

    # event curves (Fraction, Injection, Logbook): volume and text per event,
    # the event type is used as unit like in the csv export
    for event_curve in root.iter('EventCurve'):
        events = event_curve.findall('Events/Event')
        name = event_curve.findtext('Name')
        columns += [(name, event_curve.findtext('VolumeUnit') or ''), (name, event_curve.get('EventCurveType'))]
        series += [pd.Series([float(e.findtext('EventVolume')) for e in events], dtype=float),
                   pd.Series([e.findtext('EventText') or '' for e in events], dtype=object)]

    # volumes relative to the injection (injection at 0 ml) as in the csv export
    injections = [float(e.findtext('EventVolume'))
                  for event_curve in root.iter('EventCurve') if event_curve.get('EventCurveType') == 'Injection'
                  for e in event_curve.findall('Events/Event')]
    if injections:
        for i, (name, unit) in enumerate(columns):
            if i % 2 == 0:   # first column of each curve holds the volumes
                series[i] = series[i] - injections[0]

    data = pd.concat(series, axis=1, ignore_index=True)
    data.columns = pd.MultiIndex.from_tuples(columns)

    return data



def _open_padded_zip(buffer: bytes) -> zipfile.ZipFile:
    """
    Open a zip archive stored in memory. Curve archives in UNICORN result files
    can be padded with zeros after the end of central directory record, which
    prevents zipfile from finding it, so the padding is removed first.
    """

    end = buffer.rfind(b'PK\x05\x06')
    if end >= 0:
        comment_length = struct.unpack_from('<H', buffer, end + 20)[0]
        buffer = buffer[:end + 22 + comment_length]

    return zipfile.ZipFile(io.BytesIO(buffer))



def _read_net_array(buffer: bytes) -> np.ndarray:
    """
    Decode a one-dimensional numeric array serialized with the .NET
    BinaryFormatter (as stored in UNICORN result files):
    17 byte header, record type 0x0F (ArraySinglePrimitive), object id (int32),
    length (int32), primitive type (1 byte), values, message end (0x0B)
    """

    if len(buffer) < 27 or buffer[17] != 0x0F:
        raise ValueError('Unexpected binary curve format in UNICORN result file')

    length = struct.unpack_from('<i', buffer, 22)[0]
    dtypes = {0x06: '<f8', 0x08: '<i4', 0x0B: '<f4'}
    if buffer[26] not in dtypes:
        raise ValueError(f'Unsupported data type {buffer[26]} in UNICORN result file')

    return np.frombuffer(buffer, dtype=dtypes[buffer[26]], count=length, offset=27).astype(float)



def interactive_fplc(csv_path: str, height:int=600, width:int=1_000) -> None:
    """
    csv_path: str, path to the csv file containing FPLC data
    height: int, height of the plot
    width: int, width of the plot
    
    Function to make an interactive plot of FPLC data
    """

    # import csv
    data = import_fplc(csv_path)

    # split and source data
    uv_data = data['UV']
    cond_data = data['Cond']
    cB_data = data['Conc B']
    fractions = data['Fraction']
    frac_data = fractions.dropna()

    uv_source = bokeh.models.ColumnDataSource(uv_data)
    cond_source = bokeh.models.ColumnDataSource(cond_data)
    cB_source = bokeh.models.ColumnDataSource(cB_data)
    frac_source = bokeh.models.ColumnDataSource(frac_data)

    ## Figure setup
    p = bokeh.plotting.figure(
        frame_width=width,
        frame_height=height,
        x_axis_label='Volume (ml)',
        y_axis_label='Absorbance 280 nm (a.u)',
        toolbar_location='above'
    )

    # change color for primary y-axis
    p.yaxis.axis_line_color = "dodgerblue"
    p.yaxis.axis_label_text_color = "dodgerblue"

    # second y axis for conductivity
    cond_low = min(cond_data['mS/cm']) - 0.1 * min(cond_data['mS/cm'])
    cond_high = max(cond_data['mS/cm']) + 0.1 * max(cond_data['mS/cm'])
    p.extra_y_ranges['cond'] = bokeh.models.Range1d(cond_low, cond_high)
    p.add_layout(bokeh.models.LinearAxis(axis_label='Conductivity (mS/cm)', 
                                        y_range_name='cond',
                                        axis_label_text_color='orange',
                                        axis_line_color='orange'
                                        ), 'right')

    # third y axis for concentration of B
    p.extra_y_ranges['conc B'] = bokeh.models.Range1d(-2, 105)
    p.add_layout(bokeh.models.LinearAxis(axis_label='Gradient (% B)', 
                                        y_range_name='conc B',
                                        axis_label_text_color='green',
                                        axis_line_color='green'
                                        ), 'right')

    # plotting lines
    cond = p.line(source=cond_source, x='ml', y='mS/cm', line_width=2, color='orange', y_range_name='cond')
    uv = p.line(source=uv_source, x='ml', y='mAU', line_width=2, color='dodgerblue')
    cB = p.line(source=cB_source, x='ml', y='%', line_width=2, color='green', y_range_name='conc B')

    ## tooltips
    tooltips_1=[('UV280', '@{mAU} mAU')]
    tooltips_2=[('Cond', '@{mS/cm} mS/cm')]
    tooltips_3=[('% B', '@{%}%')]

    p.add_tools(bokeh.models.HoverTool(tooltips=tooltips_3, 
                                    renderers=[cB], 
                                    mode='vline', 
                                    description='Conc B'))

    p.add_tools(bokeh.models.HoverTool(tooltips=tooltips_2, 
                                    renderers=[cond], 
                                    mode='vline', 
                                    description='Conductivity'))

    p.add_tools(bokeh.models.HoverTool(tooltips=tooltips_1, 
                                    renderers=[uv], 
                                    mode='vline', 
                                    description='UV280'))

    ## legend
    legend_items = [('UV280', [uv]), ('Conductivity', [cond]), ('% B', [cB])]
    legend = bokeh.models.Legend(items=legend_items, click_policy='hide',border_line_alpha=0)
    p.add_layout(legend, 'right')

    ## Fractions
    for fraction in frac_data.iterrows():
        ml = fraction[1].values[0]
        frac = fraction[1].values[1]
        y_frac = 0.1*max(uv_data['mAU'])
        
        p.line(x=ml,
            y=[0, y_frac],
            color='black'
            )

    # adding text to fractions
    labels = bokeh.models.LabelSet(x='ml', 
                                y=y_frac, 
                                text='Fraction',
                                x_offset=0,
                                y_offset=0, 
                                source=frac_source, 
                                angle_units='deg',
                                angle=45,
                                text_font_size='10px')

    p.add_layout(labels)

    bokeh.io.show(p)

    return None


def plot_subplots(data: pd.DataFrame,
                  ax1,
                  cond: bool=False,
                  concB: bool=False,
                  fractions: bool=False,
                  min_x: float=None,
                  max_x: float=None,
                  elution: bool=False,
                  ylim: list=[],
                  sample: str='',
                  uv_channels: list=[280]
                  ):
    """
    data: pd.DataFrame, data frame containing the data exported from Unicorn
    ax1: axes object to plot on
    cond: bool, whether to plot conductivity
    concB: bool, whether to plot the concentration of B
    fractions: bool, whether to show the fractions
    min_x: float, start of x axis
    max_x: float, end of x axis
    elution: bool, whether to show only elution phase (will overwrite min_x and max_x) 
    ylim: list, manual limits for UV signal on y axis
    sample: str, sample name, will be set as figure title if provided
    uv_channels: list, list of uv wavelengths to plot

    Function to plot a chromatogram on a given figure
    """
    
    # Warning in case the user tries something stupid
    if (min_x != None or max_x != None) and elution:
        warnings.warn('Elution and min_x / max_x used! Elution will overwrite manual x-axis range!')
    
    if min_x != None and max_x != None:
        if min_x > max_x:
            warnings.warn('min_x > max_x - are you sure you want to flip the x-axis?')
        
    # using the elution entry in the logbook for x axis range
    if elution:
        log_df = data['Run Log']
        min_x = int(log_df.loc[log_df['Logbook']=='Elution']['ml'].values[0])
        try:
            idx = log_df.loc[log_df['Logbook']=='Elution']['ml'].index[0]
            max_x = math.ceil(log_df['ml'].loc[idx + 1])
        except:
            pass
    
    # for multi wavelength data
    multi_wvl_data_colors = ['tab:blue', 'tab:purple', 'tab:green']

    # check detector type and assign uv channels
    if 'UV' in data.columns:
        if len(uv_channels) > 1:
            raise ValueError('you try to extract more than one uv channel from single uv channel data')
        uv_names = ['UV']
    else:
        uv_names = []
        for channel in uv_channels:
            uv_names.append([x[0] for x in data.columns if fnmatch.fnmatch(x[0], f"UV *_{channel}")][0])

    # get available uv channels and check all channels were found
    uv_avail = set([column[0] for column in data.columns if 'UV' in column[0]])
    if len(uv_names) == 0 or len(uv_names) != len(uv_channels):
        raise ValueError(f'failed to extract uv channels! You requested {uv_channels} from available {uv_avail}')

    # assigning min and max x if not set
    if min_x == None and max_x == None:
        min_x = data[uv_names[0]]['ml'].min()
        max_x = data[uv_names[0]]['ml'].max()
        
    elif min_x == None and max_x != None:
        min_x = data[uv_names[0]]['ml'].min()
        
    elif max_x == None and min_x != None:
        max_x = data[uv_names[0]]['ml'].max()
    
    # using min_x * 0.05 for both paddings to 
    # add identical space left and right
    min_x -= min_x * 0.05
    max_x += min_x * 0.05
    
    # determine y axis limits
    uv_max = 0
    uv_min = 0
    for uv_name in uv_names:
        temp_max = data[data[uv_name]['ml'].between(min_x,max_x)][uv_name]['mAU'].max()
        temp_min = data[data[uv_name]['ml'].between(min_x,max_x)][uv_name]['mAU'].min()
        if temp_max > uv_max:
            uv_max = temp_max
        if temp_min < uv_min:
            uv_min = temp_min

    cond_max = data[data['Cond']['ml'].between(min_x,max_x)]['Cond']['mS/cm'].max()

    ax1.set_xlabel('Volume (ml)', fontsize=18, fontname='Helvetica')
    ax1.tick_params(axis='x', labelsize=15)

    # plotting UV
    if len(uv_names) == 1:
        sns.lineplot(
            data=data[data[uv_names[0]]['ml'].between(min_x,max_x)][uv_names[0]],
            x='ml', 
            y='mAU', 
            color='tab:blue', 
            ax=ax1
        ) 
                          
    else:
        for i, uv_name in enumerate(uv_names):
            ax1.plot(
                'ml',
                'mAU',
                data=data[data[uv_name]['ml'].between(min_x,max_x)][uv_name], 
                color=multi_wvl_data_colors[i],
                label=f"{uv_channels[i]} nm"
            )

    # actually setting y axis limits
    if ylim == []:
        ax1.set_ylim(uv_min-uv_max*0.05, uv_max+uv_max*0.05)
    else:
        ax1.set_ylim(*ylim)

    if len(uv_channels) == 1:
        ax1.set_ylabel(f'Absorbance {uv_channels[0]}nm (mAU)', fontsize=18, fontname='Helvetica', color='tab:blue')
    else:
        ax1.set_ylabel(f'Absorbance (mAU)', fontsize=18, fontname='Helvetica', color='black')
        
        # adding legend for uv data
        ax1.legend(
            title='Absorbance', 
            frameon=False, 
            fontsize=14, 
            title_fontsize=14
        )

    ax1.yaxis.set_tick_params(labelsize=15)

    if sum([cond, concB]) == 2:
        # plotting conductivity
        ax2 = ax1.twinx()
        cond = sns.lineplot(data=data['Cond'], x='ml', y='mS/cm', color='tab:orange', ax=ax2)
        ax2.set_ylim(0-cond_max*0.05, cond_max+cond_max*0.05)
        ax2.set_ylabel('Conductivity (mS/cm)', fontsize=18, fontname='Helvetica', color='tab:orange')
        ax2.yaxis.set_tick_params(labelsize=15)

        # plotting %B
        ax3 = ax1.twinx()
        ax3.spines.right.set_position(("axes", 1.075))
        concB = sns.lineplot(data=data['Conc B'],x='ml',y='%',color='green', ax=ax3)
        ax3.set_ylim(-5, 105)
        ax3.set_ylabel('Concentration B (%)', fontsize=18, fontname='Helvetica', color='green')
        ax3.yaxis.set_tick_params(labelsize=15)
    
    elif sum([cond, concB]) == 1:
        ax2 = ax1.twinx()
        
        if cond:
            # plotting conductivity
            cond = sns.lineplot(data=data['Cond'], x='ml', y='mS/cm', color='tab:orange', ax=ax2)
            ax2.set_ylim(0-cond_max*0.05, cond_max+cond_max*0.05)
            ax2.set_ylabel('Conductivity (mS/cm)', fontsize=18, fontname='Helvetica', color='tab:orange')
            ax2.yaxis.set_tick_params(labelsize=15)
            
        elif concB:
            # plotting concentration B
            concB = sns.lineplot(data=data['Conc B'],x='ml',y='%',color='green', ax=ax2)
            ax2.set_ylim(-5, 105)
            ax2.set_ylabel('Concentration B (%)', fontsize=18, fontname='Helvetica', color='green')
            ax2.yaxis.set_tick_params(labelsize=15)
            
    else:
        pass

    # plot fractions
    if fractions:
        
        # adjusting fraction labels
        fraction_volume = data['Fraction'].dropna().loc[1,'ml'] - data['Fraction'].dropna().loc[0,'ml']
        offset = 0.6 * fraction_volume
        text_y = uv_max * 0.03

        for row in data['Fraction'].dropna().iterrows():
            ml = row[1]['ml']
            fraction = row[1]['Fraction']

            # plotting lines and labels
            if min_x and max_x:
                if min_x < ml and ml < max_x:
                    ax1.axvline(ml, ymax=0.08, color='black', alpha=0.5)
                    ax1.text(x=ml+offset, y=text_y, s=fraction, rotation=90, fontsize=8, horizontalalignment='center')

            elif min_x:
                if min_x < ml:
                    ax1.axvline(ml, ymax=0.08, color='black', alpha=0.5)
                    ax1.text(x=ml+offset, y=text_y, s=fraction, rotation=90, fontsize=8, horizontalalignment='center')

            elif max_x:
                if ml < max_x:
                    ax1.axvline(ml, ymax=0.08, color='black', alpha=0.5)
                    ax1.text(x=ml+offset, y=text_y, s=fraction, rotation=90, fontsize=8, horizontalalignment='center')
    
    ax1.set_xlim([min_x, max_x])

    # setting plot title if sample name is provided
    if sample != '':
        ax1.set_title(sample, fontsize=18)
    
    return None


def fplc(data: pd.DataFrame,
         cond: bool=False,
         concB: bool=False,
         fractions: bool=False,
         min_x: float=None,
         max_x: float=None,
         ylim: list=[],
         elution: bool=False,
         height: int=8,
         width: int=18,
         save_svg: bool=False, 
         save_png: bool=False,
         out_file: str='plot',
         sample: str='',
         uv_channels: list=[280],
         **save_kwargs
        ):
    """
    data: pd.DataFrame, data frame containing the data exported from Unicorn
    cond: bool, whether to plot conductivity
    concB: bool, whether to plot the concentration of B
    fractions: bool, whether to show the fractions
    min_x: float, start of x axis
    max_x: float, end of x axis
    ylim: list, manual limits for UV signal on y axis
    elution: bool, whether to show only elution phase (will overwrite min_x and max_x) 
    height: int, height of the plot
    width: int, width of the plot
    save_png: bool, whether to save figure as png
    save_svg: bool, whether to save figure as svg
    out_file: str, path to output file
    sample: str, sample name, will be set as figure title if provided
    uv_channels: list, list of uv wavelengths to plot
    
    Function to plot chromatograms from FPLC data. Need to import data first using 
    wetlabtools.plot.import_fplc().
    """
    
    # initializing plot
    fig, ax1 = plt.subplots(figsize=(width,height))
    fig.subplots_adjust(right=0.75)

    # plotting the chromatogram
    plot_subplots(data=data,
                  ax1=ax1,
                  cond=cond,
                  concB=concB,
                  fractions=fractions,
                  min_x=min_x,
                  max_x=max_x,
                  elution=elution,
                  sample=sample,
                  ylim=ylim,
                  uv_channels=uv_channels
                  )

    # saving figure if path is provided
    if save_svg:
        plt.savefig(out_file + '.svg', format='svg')
        print(f'saved plot: {out_file}')
    
    if save_png:
        plt.savefig(out_file + '.png', format='png')
        print(f'saved plot: {out_file}')

    return fig


def fplc_summary(directory: str, save_figure: bool=False):
    """
    directory: str, path to the directory containing the chromatograms
    save_figure: bool, save the figure? Will be saved in the input directory

    Function to plot a panel containing His and SEC chromatograms of a protein purification.
    This function expects IMAC and SEC chromatograms for each sample in the input directory.
    Files should be named like this XXX_sample-name_His and XXX_sample-name_Sec. The script 
    will then automatically copy the sample name. If there is only IMAC or SEC data for one
    sample, the function should still work. The panel will be saved in the same directory.
    """

    # collect files
    files = [file for file in os.listdir(directory) if file.endswith('.csv')]

    # collect sample names
    samples = set([file.split('_')[-2] for file in files])

    # create subplots: 1 row for each sample, 2 columns for imac and sec
    fig, ax = plt.subplots(len(samples), 2, figsize=(20,5*len(samples)))

    # adjusting the padding around the subplots
    plt.subplots_adjust(left=0.1,
                        bottom=0.1, 
                        right=1.25, 
                        top=0.9, 
                        wspace=0.35, 
                        hspace=0.4)
        
    for i, sample in enumerate(samples):
        
        # setting axes
        if len(samples) == 1:
            ax_imac = ax[0]
            ax_sec = ax[1]
            ax_imac.set_title('IMAC', fontsize=24, fontname='Helvetica')
            ax_sec.set_title('SEC', fontsize=24, fontname='Helvetica')
        
        else:
            ax_imac = ax[i, 0]
            ax_sec = ax[i, 1]
            if i == 0:
                ax[i, 0].set_title('IMAC', fontsize=24, fontname='Helvetica')
                ax[i, 1].set_title('SEC', fontsize=24, fontname='Helvetica')
            
        # find data files
        try:
            s = sample + '_his'
            imac = [file for file in files if s.casefold() in file.casefold() and 'his'.casefold() in file.casefold()][0]
        except IndexError:
            print(f'did not find a IMAC chromatogram file for {sample}')
            imac = None
        
        try:
            s = sample + '_sec'
            sec =  [file for file in files if s.casefold() in file.casefold() and 'sec'.casefold() in file.casefold()][0]
        except IndexError:
            print(f'did not find a SEC chromatogram file for {sample}')
            sec = None

        # importing data and plotting
        if imac == None:
            # removing plot
            ax_imac.spines['top'].set_visible(False)
            ax_imac.spines['right'].set_visible(False)
            ax_imac.spines['bottom'].set_color('none')
            ax_imac.spines['left'].set_color('none')
            ax_imac.xaxis.set_ticks_position('none')
            ax_imac.yaxis.set_ticks_position('none')
            ax_imac.set_xticks([])
            ax_imac.set_yticks([])
            
        else:
            imac_data = import_fplc(os.path.join(directory, imac))
            plot_subplots(data=imac_data,
                          ax1=ax_imac,
                          elution=True,
                          cond=True,
                          concB=True,
                          fractions=True
                          )
            
            # adding sample description
            ax_imac.text(0.02, 0.9, sample, 
                        transform=ax_imac.transAxes, 
                        fontsize=16, 
                        fontname='Helvetica')
        
        if sec == None:
            ax_sec.spines['top'].set_visible(False)
            ax_sec.spines['right'].set_visible(False)
            ax_sec.spines['bottom'].set_color('none')
            ax_sec.spines['left'].set_color('none')
            ax_sec.xaxis.set_ticks_position('none')
            ax_sec.yaxis.set_ticks_position('none')
            ax_sec.set_xticks([])
            ax_sec.set_yticks([])
            
        else:
            sec_data = import_fplc(os.path.join(directory, sec))
            plot_subplots(data=sec_data,
                          ax1=ax_sec,
                          elution=False,
                          cond=False,
                          concB=False,
                          fractions=True
                          )
            
            # adding sample description
            ax_sec.text(0.02, 0.9, sample, 
                        transform=ax_sec.transAxes, 
                        fontsize=16, 
                        fontname='Helvetica')

    if save_figure:
        plt.savefig(os.path.join(directory, 'summary.png'), dpi=300, bbox_inches='tight')

    plt.show()
    return None