import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks, sosfilt, sosfiltfilt, sosfreqz
from scipy.interpolate import interp1d
import pywt
from scipy.spatial import ConvexHull

class PlotUtils:
    def __init__(self):
        pass

    @staticmethod
    def low_pass_filter(data, cutoff=20, fs=500, order=5):
        nyq = 0.5 * fs  # Nyquist Frequency
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        y = filtfilt(b, a, data)
        return y
    
    @staticmethod
    def wavelet_denoise_continuous(signal, wavelet='db1', mode='symmetric', level=None, thresholding_method='soft'):
        """
        Apply wavelet denoising on the signal for a continuous output matching the original signal size.

        Parameters:
        - signal: The noisy signal.
        - wavelet: The type of wavelet to use.
        - mode: Extension mode to handle border distortion.
        - level: The level of decomposition for the wavelet transform. If None, the maximum level is used.
        - thresholding_method: 'soft' or 'hard' thresholding.

        Returns:
        - denoised_signal: The denoised signal, with size matching the original signal.
        """
        # Determine the maximum level if not specified
        if level is None:
            level = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
        
        # Perform discrete wavelet transform
        coeff = pywt.wavedec(signal, wavelet, mode=mode, level=level)
        
        # Estimate the threshold
        sigma = np.median(np.abs(coeff[-1])) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(len(signal)))
        
        # Thresholding
        coeff[1:] = [pywt.threshold(i, value=threshold, mode=thresholding_method) for i in coeff[1:]]
        
        # Reconstruct the signal
        denoised_signal = pywt.waverec(coeff, wavelet, mode=mode)
        
        # Ensure the output size matches the original signal size
        if len(denoised_signal) != len(signal):
            denoised_signal = np.resize(denoised_signal, len(signal))
        
        return denoised_signal
    
    @staticmethod
    def smooth_transitions(signal):
        fs = 1000  # Sampling frequency
        
        # Function to apply Butterworth filter
        def butter_filter(data, cutoff, fs, btype, order=5):
            nyq = 0.5 * fs
            normal_cutoff = cutoff / nyq
            b, a = butter(order, normal_cutoff, btype=btype, analog=False)
            y = filtfilt(b, a, data)
            return y
        
        # Identify constant parts (where difference is close to 0)
        # Calculate the rolling difference within the window size
        threshold=0.001
        window_size=200
        rolling_diff = np.abs(np.diff(signal, n=1))
        rolling_diff = np.convolve(rolling_diff, np.ones(window_size)/window_size, mode='same')
        # Identify constant segments based on the threshold
        is_constant = rolling_diff < threshold
        # To compensate for the decrease in length due to diff, prepend a value
        is_constant = np.insert(is_constant, 0, True)
        
        high_pass_cutoff = 5
        low_pass_cutoff = 10
        high_freq_signal = butter_filter(signal, low_pass_cutoff, fs, 'high')
        low_freq_signal = butter_filter(signal, high_pass_cutoff, fs, 'low')

        # Detect peaks and troughs
        peaks, _ = find_peaks(high_freq_signal, height=0.1)
        troughs, _ = find_peaks(-high_freq_signal, height=0.1)
        
        t = np.arange(len(signal))
        interp_peaks = np.interp(t, t[peaks], high_freq_signal[peaks])
        interp_troughs = np.interp(t, t[troughs], -high_freq_signal[troughs])
        interp_troughs = -interp_troughs  # Correcting polarity for troughs
        interp_combined = (interp_peaks + interp_troughs) / 2 # Averaging interpolated signals
        
        combined_signal = low_freq_signal + interp_combined
        
        # Restore constant parts to their original values
        combined_signal[is_constant] = signal[is_constant]
        
        return combined_signal

    
    @staticmethod
    def process_signal(signal, fs=1000, lowcut=3, highcut=300):
        def butter_lowpass(cutoff, fs, order=5):
            nyq = 0.5 * fs
            normal_cutoff = cutoff / nyq
            sos = butter(order, normal_cutoff, btype='low', output='sos')
            return sos

        def butter_bandpass(lowcut, highcut, fs, order=5):
            nyq = 0.5 * fs
            low = lowcut / nyq
            high = highcut / nyq
            sos = butter(order, [low, high], analog=False, btype='band', output='sos')
            return sos

        def find_stable_regions(signal, threshold=0.08, fs=1):
            derivative = np.diff(signal)
            normalized_threshold = threshold / fs
            stable_points = np.abs(derivative) < normalized_threshold
            # Identify the breaks where stable regions end and start
            breaks = np.diff(np.where(stable_points)[0]) != 1
            stable_regions = np.split(np.where(stable_points)[0], np.where(breaks)[0] + 1)
            return stable_regions

        t = np.arange(len(signal))

        # Decompose the signal
        sos_high = butter_bandpass(lowcut, highcut, fs, order=2)
        high_freq_signal = sosfiltfilt(sos_high, signal)
        sos_low = butter_lowpass(lowcut, fs, order=2)
        low_freq_signal = sosfiltfilt(sos_low, signal)

        # Initialize envelope as a copy of the high-frequency signal for modification
        high_freq_envelope = np.copy(high_freq_signal)
        all_peaks = []

        # Find stable regions in the original signal (placeholder implementation)
        stable_regions = find_stable_regions(signal)

        # Process each variable region between stable regions
        for region in stable_regions:
            if len(region) < 2:  # Skip if the region is too small
                continue
            start_index, end_index = region[0], region[-1]
            segment = high_freq_signal[start_index:end_index+1]

            # Detect peaks within the segment
            peaks, _ = find_peaks(segment, prominence=0.0001, height=1)
            peaks += start_index  # Adjust indices to match original signal
            all_peaks.extend(peaks)

            if len(peaks) > 1:
                # Interpolate between peaks to create a smooth envelope for the segment
                peak_values = segment[peaks - start_index]
                peak_times = t[peaks]
                envelope_interpolator = interp1d(peak_times, peak_values, kind='linear', bounds_error=False, fill_value="extrapolate")
                high_freq_envelope[start_index:end_index+1] = envelope_interpolator(t[start_index:end_index+1])

        # Combine processed high-frequency signal with low-frequency signal
        combined_signal = high_freq_envelope + low_freq_signal - high_freq_signal

        # Plotting for debugging
        fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        axs[0].plot(t, signal, label='Original Signal')
        axs[1].plot(t, high_freq_signal, label='High-Frequency Signal')
        axs[1].plot(t[all_peaks], high_freq_signal[all_peaks], 'rx', label='Detected Peaks')
        axs[2].plot(t, high_freq_envelope, label='High-Frequency Envelope', color='orange')
        axs[3].plot(t, combined_signal, label='Processed Signal', linewidth=2, color='green')

        for ax in axs:
            ax.legend()
            ax.set_xlabel('Time')
            ax.set_ylabel('Amplitude')

        axs[0].set_title('Original Signal')
        axs[1].set_title('High-Frequency Signal with Peaks')
        axs[2].set_title('High-Frequency Envelope')
        axs[3].set_title('Processed Signal')
        plt.tight_layout()
        plt.show()

    def plot_debug(self, states, actions, predicted_states):
        """
        Plot positions, orientations, and control inputs over time.
        """
        timesteps = np.arange(states.shape[0])
        fig, axs = plt.subplots(2, 3, figsize=(15, 20))
        # Position plots
        for i, label in enumerate(['X Position', 'Y Position', 'Z Position']):
            axs[0, i].plot(timesteps, predicted_states[1:, i], label='mppi dynamics update')
            axs[0, i].set_title(label)
            axs[0, i].set_xlabel('Time Step')
            axs[0, i].set_ylabel('Position')
            axs[0, i].legend()
        for i, label in enumerate(['X Velocity', 'Y Velocity', 'Z Velocity']):
            axs[1, i].plot(timesteps, predicted_states[1:, i+3], label='mppi dynamics update')
            axs[1, i].set_title(label)
            axs[1, i].set_xlabel('Time Step')
            axs[1, i].set_ylabel('Velocity')
            axs[1, i].legend()

        fig, axs = plt.subplots(2, 3, figsize=(15, 20))
        # Position plots
        for i, label in enumerate(['Roll', 'Pitch', 'Yaw']):
            axs[0, i].plot(timesteps, predicted_states[1:, i+6], label='mppi dynamics update')
            axs[0, i].set_title(label)
            axs[0, i].set_xlabel('Time Step')
            axs[0, i].set_ylabel('Att')
            axs[0, i].legend()
        for i, label in enumerate(['Wx', 'Wy', 'Wz']):
            axs[1, i].plot(timesteps, predicted_states[1:, i+9], label='mppi dynamics update')
            axs[1, i].set_title(label)
            axs[1, i].set_xlabel('Time Step')
            axs[1, i].set_ylabel('Omega')
            axs[1, i].legend()

        fig, axs = plt.subplots(3, 3, figsize=(15, 20))
        # Position plots
        for i, label in enumerate(['X Position', 'Y Position', 'Z Position']):
            axs[0, i].plot(timesteps, states[:, i], label=label)
            # axs[0, i].plot(timesteps, predicted_states[1:, i], label='mppi dynamics update')
            print(states.shape)
            print(predicted_states.shape)
            axs[0, i].set_title(label)
            axs[0, i].set_xlabel('Time Step')
            axs[0, i].set_ylabel('Position')
            axs[0, i].legend()

        for i, label in enumerate(['X Velocity', 'Y Velocity', 'Z Velocity']):
            axs[1, i].plot(timesteps, states[:, i+3], label=label)
            # axs[1, i].plot(timesteps, predicted_states[1:, i+3], label='mppi dynamics update')
            axs[1, i].set_title(label)
            axs[1, i].set_xlabel('Time Step')
            axs[1, i].set_ylabel('Velocity')
            axs[1, i].legend()

        # Control inputs plots
        for i, label in enumerate(['Fx', 'Fy', 'Fz']):
            axs[2, i].plot(timesteps, actions[:, i], label=label)
            axs[2, i].set_title(f'Control Input {label}')
            axs[2, i].set_xlabel('Time Step')
            axs[2, i].set_ylabel('Control Input Value')
            axs[2, i].legend()

        fig, axs = plt.subplots(3, 3, figsize=(15, 20))
        # Position plots
        for i, label in enumerate(['Roll', 'Pitch', 'Yaw']):
            axs[0, i].plot(timesteps, states[:, i+6], label=label)
            # axs[0, i].plot(timesteps, predicted_states[1:, i+6], label='mppi dynamics update')
            print(states.shape)
            print(predicted_states.shape)
            axs[0, i].set_title(label)
            axs[0, i].set_xlabel('Time Step')
            axs[0, i].set_ylabel('Att')
            axs[0, i].legend()

        for i, label in enumerate(['Wx', 'Wy', 'Wz']):
            axs[1, i].plot(timesteps, states[:, i+9], label=label)
            # axs[1, i].plot(timesteps, predicted_states[1:, i+9], label='mppi dynamics update')
            axs[1, i].set_title(label)
            axs[1, i].set_xlabel('Time Step')
            axs[1, i].set_ylabel('Omega')
            axs[1, i].legend()

        # Control inputs plots
        for i, label in enumerate(['Mx', 'My', 'Mz']):
            axs[2, i].plot(timesteps, actions[:, i+3], label=label)
            axs[2, i].set_title(f'Control Input {label}')
            axs[2, i].set_xlabel('Time Step')
            axs[2, i].set_ylabel('Control Input Value')
            axs[2, i].legend()

        plt.tight_layout()
        plt.show()
        

    def plot_results(self, states, actions, contact_forces, contact_torques, predicted_states, predicted_dynamics_agg, predicted_contact_forces, lqr_actions, predict):
        """
        Plot positions, orientations, and control inputs over time.
        """
        print("plotting")
        timesteps = np.arange(states.shape[0])
        fig, axs = plt.subplots(1, 3, figsize=(15, 20))
        # Position plots
        for i, label in enumerate(['X Position', 'Y Position', 'Z Position']):
            # axs[0, i].plot(timesteps, states[:, i], label=label)
            # axs[0, i].plot(timesteps, predicted_states[:, i], label=label)
            print(states.shape)
            print(predicted_states.shape)
            # axs[i].plot(timesteps, predicted_states[1:, i], label='mppi dynamics update')
            axs[i].set_title(label)
            axs[i].set_xlabel('Time Step')
            axs[i].set_ylabel('Position')
            axs[i].legend()

        fig, axs = plt.subplots(4, 3, figsize=(15, 20))

        # Position plots
        for i, label in enumerate(['X Position', 'Y Position', 'Z Position']):
            axs[0, i].plot(timesteps, states[:, i], label=label)
            # axs[0, i].plot(timesteps, predicted_states[:, i], label=label)
            print(states.shape)
            print(predicted_states.shape)
            # axs[0, i].plot(timesteps, predicted_states[1:, i], label='mppi dynamics update')
            if predict:
                axs[0, i].plot(timesteps, predicted_states[:, :, i], label='learned')
                axs[0, i].plot(timesteps, asdf[:, i], label='first principle')
            axs[0, i].set_title(label)
            axs[0, i].set_xlabel('Time Step')
            axs[0, i].set_ylabel('Position')
            axs[0, i].legend()

        # Orientation plots
        for i, label in enumerate(['Roll', 'Pitch', 'Yaw']):
            axs[1, i].plot(timesteps, states[:, i+6], label=label)
            # axs[1, i].plot(timesteps, predicted_states[1:, i+6], label='mppi dynamics update')
            if predict:
                axs[1, i].plot(timesteps, predicted_states[:, :, i+6], label='learned')
                axs[1, i].plot(timesteps, asdf[:, i+6], label='first principle')
            axs[1, i].set_title(label)
            axs[1, i].set_xlabel('Time Step')
            axs[1, i].set_ylabel('Angle (rad)')
            axs[1, i].legend()

        # Control inputs plots
        for i, label in enumerate(['Fx', 'Fy', 'Fz']):
            axs[2, i].plot(timesteps, actions[:, i], label=label)
            axs[2, i].set_title(f'Control Input {label}')
            axs[2, i].set_xlabel('Time Step')
            axs[2, i].set_ylabel('Control Input Value')
            axs[2, i].legend()

        for i, label in enumerate(['Mx', 'My', 'Mz']):
            axs[3, i].plot(timesteps, actions[:, i+3], label=label)
            axs[3, i].set_title(f'Control Input {label}')
            axs[3, i].set_xlabel('Time Step')
            axs[3, i].set_ylabel('Control Input Value')
            axs[3, i].legend()
        
        fig, axs = plt.subplots(2, 3, figsize=(15, 20))

        # Control inputs plots
        for i, label in enumerate(['Fx', 'Fy', 'Fz']):
            axs[0, i].plot(timesteps, lqr_actions[:, i], label=label)
            axs[0, i].set_title(f'Control Input {label}')
            axs[0, i].set_xlabel('Time Step')
            axs[0, i].set_ylabel('Control Input Value')
            axs[0, i].legend()

        for i, label in enumerate(['Mx', 'My', 'Mz']):
            axs[1, i].plot(timesteps, lqr_actions[:, i+3], label=label)
            axs[1, i].set_title(f'Control Input {label}')
            axs[1, i].set_xlabel('Time Step')
            axs[1, i].set_ylabel('Control Input Value')
            axs[1, i].legend()

        # Plotting
        # fig, axs = plt.subplots(3, 1, figsize=(15, 20))
        # axs[0].plot(filtered_forces[:, 0])
        # axs[0].set_ylabel('Contact Force X')
        # axs[1].plot(filtered_forces[:, 1])
        # axs[1].set_ylabel('Contact Force Y')
        # axs[2].plot(filtered_forces[:, 2])
        # axs[2].set_ylabel('Contact Force Z')

        # predicted_contact_forces[:700] = 0
        # contact_forces[:700] = 0
        
        # axs[0].plot(predicted_contact_forces[:, 0], label='predicted')
        # axs[0].set_ylabel('predicted contact Force X')
        # axs[1].plot(predicted_contact_forces[:, 1], label='predicted')
        # axs[1].set_ylabel('predicted contact Force Y')
        # axs[2].plot(predicted_contact_forces[:, 2], label='predicted')
        # axs[2].set_ylabel('predicted contact Force Z')

        # axs[0].plot(2.302499999999999*dt*predicted_dynamics_agg[:, 3])
        # axs[0].set_ylabel('predicted Force X')
        # axs[1].plot(2.302499999999999*dt*predicted_dynamics_agg[:, 4])
        # axs[1].set_ylabel('predicted Force Y')
        # axs[2].plot(2.302499999999999*dt*predicted_dynamics_agg[:, 5])
        # axs[2].set_ylabel('predicted Force Z')
        # print("contact force size = ", contact_forces.shape)
        # contact_forces_denoised = contact_forces.copy()
        # contact_forces_denoised[:, 0] = self.smooth_transitions(contact_forces[:, 0])
        # contact_forces_denoised[:, 1] = self.smooth_transitions(contact_forces[:, 1])
        # contact_forces_denoised[:, 2] = self.smooth_transitions(contact_forces[:, 2])

        # contact_forces_denoised[:, 0] = self.smooth_transitions(contact_forces[:, 0], contact_forces_denoised[:, 0])
        # contact_forces_denoised[:, 1] = self.smooth_transitions(contact_forces[:, 1], contact_forces_denoised[:, 1])
        # contact_forces_denoised[:, 2] = self.smooth_transitions(contact_forces[:, 2], contact_forces_denoised[:, 2])

        # print("contact force size = ", contact_forces.shape)
        # axs[0].plot(contact_forces[:, 0], label='sensor', alpha=0.6)
        # axs[0].set_ylabel('Contact Force X')
        # axs[1].plot(contact_forces[:, 1], label='sensor', alpha=0.6)
        # axs[1].set_ylabel('Contact Force Y')
        # axs[2].plot(contact_forces[:, 2], label='sensor', alpha=0.6)
        # axs[2].set_ylabel('Contact Force Z')
        # # axs[0].plot(contact_forces_denoised[:, 0])
        # # axs[0].set_ylabel('Contact Force X')
        # # axs[1].plot(contact_forces_denoised[:, 1])
        # # axs[1].set_ylabel('Contact Force Y')
        # # axs[2].plot(contact_forces_denoised[:, 2])
        # # axs[2].set_ylabel('Contact Force Z')
        # axs[0].legend()
        # axs[1].legend()
        # axs[2].legend()


        # fig, axs = plt.subplots(3, 1, figsize=(15, 20))
        # dyn = (next_states - states)/0.02
        # axs[0].plot(predicted_dynamics_agg[:, 3], label='acc dynamics')
        # axs[1].plot(predicted_dynamics_agg[:, 4], label='acc dynamics')
        # axs[2].plot(predicted_dynamics_agg[:, 5], label='acc dynamics')

        # axs[0].plot(dyn[:, 3], label='acc real')
        # axs[1].plot(dyn[:, 4], label='acc real')
        # axs[2].plot(dyn[:, 5], label='acc real')
        # axs[0].legend()
        # axs[1].legend()
        # axs[2].legend()
        plt.tight_layout()
        plt.show()
        return contact_forces
