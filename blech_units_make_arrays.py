# Import stuff!
import numpy as np
import tables
import easygui
import sys
import os

# Get name of directory with the data files
try:
    dir_name = sys.argv[1]
    print(dir_name)
    if dir_name == '-f':
        dir_name = easygui.diropenbox('Select the dir path where data are saved')
except:
    dir_name = easygui.diropenbox('Select the dir path where data are saved')
# dir_name = '/media/jianyoulin/JY_Ephys/datasets_sorting_testing/NM43_2500ms_160515_104159/'
os.chdir(dir_name)

# Look for the hdf5 file in the directory
file_list = os.listdir('./')
hdf5_name = ''
for files in file_list:
    if files[-2:] == 'h5':
        hdf5_name = files

# Open the hdf5 file
hf5 = tables.open_file(hdf5_name, 'r+')

# Grab the names of the arrays containing digital inputs, and pull the data into a numpy array
dig_in_nodes = hf5.list_nodes('/digital_in')
dig_in = []
dig_in_pathname = []
for node in dig_in_nodes:
    dig_in_pathname.append(node._v_pathname)
    exec("dig_in.append(hf5.root.digital_in.%s[:])" % dig_in_pathname[-1].split('/')[-1])
dig_in = np.array(dig_in)

# Get the stimulus delivery times - take the end of the stimulus pulse as the time of delivery
dig_on = []
for i in range(len(dig_in)):
    dig_on.append(np.where(dig_in[i,:] == 1)[0])
start_points = []
end_points = []
for on_times in dig_on:
    start = []
    end = []
    try:
        start.append(on_times[0]) # Get the start of the first trial
    except:
        pass # Continue without appending anything if this port wasn't on at all
    for j in range(len(on_times) - 1):
        if np.abs(on_times[j] - on_times[j+1]) > 30:
            end.append(on_times[j])
            start.append(on_times[j+1])
    try:
        end.append(on_times[-1]) # append the last trial which will be missed by this method
    except:
        pass # Continue without appending anything if this port wasn't on at all
    start_points.append(np.array(start))
    end_points.append(np.array(end))	

# Show the user the number of trials on each digital input channel, and ask them to confirm
check = easygui.ynbox(msg = 'Digital input channels: ' + str(dig_in_pathname) + '\n' + 'No. of trials: ' + str([len(ends) for ends in end_points]), title = 'Check and confirm the number of trials detected on digital input channels')
# Go ahead only if the user approves by saying yes
if check:
    pass
else:
    print("Well, if you don't agree, blech_clust can't do much!")
    sys.exit()

# Ask the user which digital input channels should be used for getting spike train data, and convert the channel numbers into integers for pulling stuff out of change_points
if len(dig_in_pathname) == 1:
    dig_in_pathname.append('Do not choose me!')
    
dig_in_channels = easygui.multchoicebox(msg = 'Which digital input channels should be used to produce spike train data trial-wise?', choices = ([path for path in dig_in_pathname]))
dig_in_channel_nums = []
for i in range(len(dig_in_pathname)):
    if dig_in_pathname[i] in dig_in_channels:
        dig_in_channel_nums.append(i)

# Ask the user which digital input channels should be used for conditioning the stimuli channels above (laser channels for instance)
lasers = easygui.multchoicebox(msg = 'Which digital input channels were used for lasers? Click clear all and continue if you did not use lasers', choices = ([path for path in dig_in_pathname]))
laser_nums = []
if lasers:
    for i in range(len(dig_in_pathname)):
        if dig_in_pathname[i] in lasers:
            laser_nums.append(i)

# Ask the user for the pre and post stimulus durations to be pulled out, and convert to integers
durations = easygui.multenterbox(msg = 'What are the signal durations pre and post stimulus that you want to pull out', fields = ['Pre stimulus (ms)', 'Post stimulus (ms)'])
for i in range(len(durations)):
    durations[i] = int(durations[i])

# Delete the spike_trains node in the hdf5 file if it exists, and then create it
try:
    hf5.remove_node('/spike_trains', recursive = True)
except:
    pass
hf5.create_group('/', 'spike_trains')

# Get list of units under the sorted_units group. Find the latest/largest spike time amongst the units, and get an experiment end time (to account for cases where the headstage fell off mid-experiment)
units = hf5.list_nodes('/sorted_units')
expt_end_time = 0
for unit in units:
    if unit.times[-1] > expt_end_time:
        expt_end_time = unit.times[-1]

# Go through the dig_in_channel_nums and make an array of spike trains of dimensions (# trials x # units x trial duration (ms)) - use end of digital input pulse as the time of taste delivery
laser_on_durations = []
laser_onset_lags = []
for i in range(len(dig_in_channels)):
    spike_train = []
    for j in range(len(end_points[dig_in_channel_nums[i]])):
        # Skip the trial if the headstage fell off before it
        if end_points[dig_in_channel_nums[i]][j] >= expt_end_time:
            continue
        # Otherwise run through the units and convert their spike times to milliseconds
        else:
            spikes = np.zeros((len(units), durations[0] + durations[1]))
            for k in range(len(units)):
                # Get the spike times around the end of taste delivery
                spike_times = np.where((units[k].times[:] <= end_points[dig_in_channel_nums[i]][j] + durations[1]*30)*(units[k].times[:] >= end_points[dig_in_channel_nums[i]][j] - durations[0]*30))[0]
                spike_times = units[k].times[spike_times]
                spike_times = spike_times - end_points[dig_in_channel_nums[i]][j]
                spike_times = (spike_times/30).astype(int) + durations[0]
                # Drop any spikes that are too close to the ends of the trial
                spike_times = spike_times[np.where((spike_times >= 0)*(spike_times < durations[0] + durations[1]))[0]]
                spikes[k, spike_times] = 1
                #for l in range(durations[0] + durations[1]):
                #	spikes[k, l] = len(np.where((units[k].times[:] >= end_points[dig_in_channel_nums[i]][j] - (durations[0]-l)*30)*(units[k].times[:] < end_points[dig_in_channel_nums[i]][j] - (durations[0]-l-1)*30))[0])
                    
        # Append the spikes array to spike_train 
        spike_train.append(spikes)
    # And add spike_train to the hdf5 file
    hf5.create_group('/spike_trains', str.split(dig_in_channels[i], '/')[-1])
    spike_array = hf5.create_array('/spike_trains/%s' % str.split(dig_in_channels[i], '/')[-1], 'spike_array', np.array(spike_train))
    hf5.flush()

    # Make conditional stimulus array for this digital input if lasers were used
    if laser_nums:
        # laser_on_durations = []
        # laser_onset_lags = []
        cond_array = np.zeros(len(end_points[dig_in_channel_nums[i]]))
        laser_start = np.zeros(len(end_points[dig_in_channel_nums[i]]))
        # Also make an array to note down the firing of the lasers one by one - for experiments where only 1 laser was fired at a time. This has 3 sorts of laser on conditions - each laser on alone, and then both on together
        laser_single = np.zeros((len(end_points[dig_in_channel_nums[i]]), 2))
        for j in range(len(end_points[dig_in_channel_nums[i]])):
            # Skip the trial if the headstage fell off before it - mark these trials by -1
            if end_points[dig_in_channel_nums[i]][j] >= expt_end_time:
                cond_array[j] = -1
            # Else run through the lasers and check if the lasers went off within 5 secs of the stimulus delivery time
            for laser in range(len(laser_nums)):
                on_trial = np.where(np.abs(end_points[laser_nums[laser]] - end_points[dig_in_channel_nums[i]][j]) <= 5*30000)[0]
                if len(on_trial) > 0:
                    # Mark this laser appropriately in the laser_single array
                    laser_single[j, laser] = 1.0
                    # If the lasers did go off around stimulus delivery, get the duration and start time in ms (from end of taste delivery) of the laser trial (as a multiple of 10 - so 53 gets rounded off to 50)
                    cond_array[j] = 10*int((end_points[laser_nums[laser]][on_trial][0] - start_points[laser_nums[laser]][on_trial][0])/300)
                    laser_start[j] = 10*int((start_points[laser_nums[laser]][on_trial][0] - end_points[dig_in_channel_nums[i]][j])/300)
        # Write the conditional stimulus duration array to the hdf5 file
        laser_durations = hf5.create_array('/spike_trains/%s' % str.split(dig_in_channels[i], '/')[-1], 'laser_durations', cond_array)
        laser_onset_lag = hf5.create_array('/spike_trains/%s' % str.split(dig_in_channels[i], '/')[-1], 'laser_onset_lag', laser_start)
        laser_on_durations.append(laser_durations)
        laser_onset_lags.append(laser_onset_lag)
        on_laser = hf5.create_array('/spike_trains/%s' % str.split(dig_in_channels[i], '/')[-1], 'on_laser', laser_single)
        hf5.flush() 

if laser_nums:
    # fixed laser sampling error if occurred - check if the laser durations and onset latencies are correct, and if not, fix them
    fix = False
    laser_on_durations = np.unique(np.concatenate(laser_on_durations))
    laser_onset_lags = np.unique(np.concatenate(laser_onset_lags))
    confirm = input("laser_durations: " + str(laser_on_durations) + \
                    "\nlaser_onset_lags: " + str(laser_onset_lags) + \
                    "\nAre these correct? (y/n): 	")
    if confirm == 'n':
        fix = True
    if fix:

        # Ask the user for the correct laser duration and convert to integers
        num_durations = easygui.multenterbox(msg = "How many laser durations were used in this experiment?", 
                                             fields = ["Number of Laser durations"])
        num_durations = int(num_durations[0])

        lsr_durations = easygui.multenterbox(msg = "What are the laser durations used in this experiment (control duration [i.e., 0 ms] added automatically)?", 
                                         fields = ["Duration{}".format(num + 1) for num in range(num_durations)])
        for i in range(len(lsr_durations)):
            lsr_durations[i] = int(lsr_durations[i])
        lsr_durations.append(0)

        # Ask for the correct laser onset latencies
        num_latencies = easygui.multenterbox(msg = "How many latencies were used in this experiment?", 
                                             fields = ["Number of Laser onset latencies"])
        num_latencies = int(num_latencies[0])

        lsr_latencies = easygui.multenterbox(msg = "What are the latencies of laser onset used for this experiment?", 
                                         fields = ["Latency{}".format(num + 1) for num in range(num_latencies)])
        for i in range(len(lsr_latencies)):
            lsr_latencies[i] = int(lsr_latencies[i])
        lsr_latencies.append(0)

        trains_dig_in = hf5.list_nodes('/spike_trains')

        # Checking the laser-duration array to find sampling errors and correct them
        for dig_in in range(len(trains_dig_in)):
            for duration in range(len(trains_dig_in[dig_in].laser_durations)):
                if trains_dig_in[dig_in].laser_durations[duration] not in lsr_durations:
                    diff = np.absolute(np.array(lsr_durations) - trains_dig_in[dig_in].laser_durations[duration])
                    trains_dig_in[dig_in].laser_durations[duration] = lsr_durations[np.argmin(diff)]
        hf5.flush()

        # Checking the laser onset latency array to find sampling errors and correct them
        for dig_in in range(len(trains_dig_in)):
            for latency in range(len(trains_dig_in[dig_in].laser_onset_lag)):
                if trains_dig_in[dig_in].laser_onset_lag[latency] not in lsr_latencies:
                    diff = np.absolute(np.array(lsr_latencies) - trains_dig_in[dig_in].laser_onset_lag[latency])
                    trains_dig_in[dig_in].laser_onset_lag[latency] = lsr_latencies[np.argmin(diff)]
        hf5.flush()

# construct and save trial types in hdf5 file
trains_dig_in = hf5.list_nodes('/spike_trains')
num_trials = trains_dig_in[0].spike_array.shape[0]
num_tastes = len(trains_dig_in)
laser = np.empty(shape = (num_tastes*num_trials, 2), dtype = float)

# Now fill in the responses and laser (duration,lag) tuples
for k in range(num_tastes):
    # If the lasers were used, get the appropriate durations and lags. Else assign zeros to both
    try:
        laser[num_trials*k:num_trials*(k+1)] = np.vstack((trains_dig_in[k].laser_durations[:], trains_dig_in[k].laser_onset_lag[:])).T
    except:
        laser[num_trials*k:num_trials*(k+1)] = np.zeros((num_trials, 2))

# Create an ancillary_analysis group in the hdf5 file, and write these arrays to that group

try:
    hf5.remove_node('/ancillary_analysis/trials', recursive = True)
    hf5.remove_node('/ancillary_analysis/laser_combination_d_l', recursive = True)
except:
    pass

# First pull out the unique laser(duration,lag) combinations - these are the same irrespective of the unit and time
# unique_lasers = np.vstack({tuple(row) for row in laser[:, :]})
unique_lasers = np.unique(laser, axis=0)
unique_lasers = unique_lasers[unique_lasers[:, 0].argsort(), :]
unique_lasers = unique_lasers[unique_lasers[:, 1].argsort(), :]
# Now get the sets of trials with these unique duration and lag combinations
trials = []
for i in range(len(unique_lasers)):
    this_trials = [j for j in range(laser.shape[0]) if np.array_equal(laser[j, :], unique_lasers[i, :])]
    trials.append(this_trials)
trials = np.array(trials)

# Save the trials and unique laser combos to the hdf5 file as well
try:
    hf5.create_group('/', 'ancillary_analysis')
except:
     pass
hf5.create_array('/ancillary_analysis', 'trials', trials)
hf5.create_array('/ancillary_analysis', 'laser_combination_d_l', unique_lasers)
hf5.flush()

hf5.close()
                        



    




