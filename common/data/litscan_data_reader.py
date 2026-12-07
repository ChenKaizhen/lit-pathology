# -*- coding: utf-8 -*-
"""
Created on Mon Aug 26 14:35:09 2024

@author: litonehz
"""
import math

import numpy as np
import json
import os
import tifffile
import time
from tifffile import TiffFile, TiffWriter
from natsort import ns, natsorted
from enum import Enum
import re
from contextlib import closing

from common.data.litscan_tiff_pages import iter_tiff_pages
from common.utils import litscan_log


class Acquisitionorder(Enum):
    ACQ_Order_XYCZT = 0
    ACQ_Order_XYCZPT = 1
    ACQ_Order_XYZCT = 2
    ACQ_Order_XYZCPT = 3
    ACQ_Order_XYZCPVT = 4
    ACQ_Order_XYCZPVT = 5

IMAGE_FILE_LIMIT_4G = 4 * 1024**3  # 4GB
IMAGE_FILE_LIMIT_16G = 16 * 1024**3  # 16GB
DEFAULT_IMAGE_TILE_WIDTH = 1024
DEFAULT_IMAGE_TILE_HEIGHT = 1024

class litoneTiff:
    def __init__(self, folder_path):
        self.tp = 0
        self.v = 0
        self.p = 0
        self.c = 0
        self.z = 0
        self.x = 0
        self.y = 0
        self.groupslices = 0
        self.acquireOrder = 0
        self.PixelSize = 0.0
        self.PixelSize_Y = 0.0
        self.step = 0.0
        self.folder_path = folder_path
        self.imagelist = []
        self.deltaTime = []
        self.tags = {}
        litscan_log.initialize()

    def _get_default_image_description(self, images=None, channels=None, slices=None, spacing = None,order='czt', frames=1, deltatime=0):
        channels = self.c if channels is None else channels
        slices = self.z if slices is None else slices
        images = channels * slices if images is None else images
        spacing = self.step if spacing is None else spacing
        return (
            f"ImageJ=1.52e\n"
            f"images={images}\n"
            f"channels={channels}\n"
            f"slices={slices}\n"
            f"frames={frames}\n"
            f"unit=um\n"
            f"spacing={spacing}\n"
            f"deltatime={int(deltatime):016d}\n"
            f"utc=1\n"
            f"loop=false\n"
            f"tiffv=2.00e\n"
            f"order={order}"
        )

    def IS_ACQORDER_CHANNEL_FIRST(self, acqOrder):
        if (Acquisitionorder(acqOrder) == Acquisitionorder.ACQ_Order_XYCZT
                or Acquisitionorder(acqOrder) == Acquisitionorder.ACQ_Order_XYCZPT
                or Acquisitionorder(acqOrder) == Acquisitionorder.ACQ_Order_XYCZPVT):
            return 1
        else:
            return 0

    @staticmethod
    def get_first_tiff_series_files(image_paths):
        paths = natsorted(image_paths, alg=ns.PATH)
        if not paths:
            raise ValueError('No TIFF files available')

        first_path = paths[0]
        first_name = os.path.basename(first_path)
        match = re.match(r'^(.*)_g_(\d+)\.(tif|tiff)$', first_name, re.IGNORECASE)
        if match is None:
            return [first_path]

        prefix = match.group(1)
        grouped = {}
        pattern = re.compile(re.escape(prefix) + r'_g_(\d+)\.(tif|tiff)$', re.IGNORECASE)
        for path in paths:
            item = pattern.fullmatch(os.path.basename(path))
            if item is None:
                continue
            group_index = int(item.group(1))
            if group_index in grouped:
                raise ValueError(f'Duplicate TIFF group {group_index}')
            grouped[group_index] = path

        if 0 not in grouped:
            raise ValueError('TIFF group 0 is required')
        expected_groups = list(range(max(grouped) + 1))
        if sorted(grouped) != expected_groups:
            raise ValueError('TIFF groups must be contiguous from group 0')
        return [grouped[index] for index in expected_groups]

    def get_logical_page_index(self, channel, z_index, channels=None, z_slices=None, acquisition_order=None):
        channels = self.c if channels is None else channels
        z_slices = self.z if z_slices is None else z_slices
        acquisition_order = self.acquireOrder if acquisition_order is None else acquisition_order
        if channels < 1 or z_slices < 1:
            raise ValueError('Channel and Z dimensions must be positive')
        if channel < 0 or channel >= channels:
            raise IndexError('Channel index is out of range')
        if z_index < 0 or z_index >= z_slices:
            raise IndexError('Z index is out of range')
        if self.IS_ACQORDER_CHANNEL_FIRST(acquisition_order):
            return z_index * channels + channel
        return channel * z_slices + z_index

    def iter_selected_pages(self, image_paths, channel_z_indices, channels=None, z_slices=None,
                            acquisition_order=None, abort_checker=None):
        series_files = self.get_first_tiff_series_files(image_paths)
        channel_z_indices = list(channel_z_indices)
        page_counts = []
        for path in series_files:
            if abort_checker and abort_checker():
                return None
            with TiffFile(path) as tif:
                page_counts.append(len(tif.pages))

        logical_pages = [
            self.get_logical_page_index(channel, z_index, channels, z_slices, acquisition_order)
            for channel, z_index in channel_z_indices
        ]
        total_pages = sum(page_counts)
        if logical_pages and max(logical_pages) >= total_pages:
            raise IndexError('Logical TIFF page is out of range')

        resolved = []
        for logical_page in logical_pages:
            page_offset = logical_page
            for file_index, page_count in enumerate(page_counts):
                if page_offset < page_count:
                    resolved.append((file_index, page_offset))
                    break
                page_offset -= page_count

        requests = ((series_files[file_index], local_page) for file_index, local_page in resolved)
        expected_shape = None
        with closing(iter_tiff_pages(requests, abort_checker=abort_checker)) as pages:
            for result_index, image in pages:
                if image.ndim != 2:
                    raise ValueError('Selected TIFF pages must be 2D grayscale images')
                if expected_shape is None:
                    expected_shape = image.shape
                elif image.shape != expected_shape:
                    raise ValueError('Selected TIFF pages have inconsistent dimensions')
                yield result_index, image

    def read_selected_pages(self, image_paths, channel_z_indices, channels=None, z_slices=None,
                            acquisition_order=None, abort_checker=None):
        channel_z_indices = list(channel_z_indices)
        output = [None] * len(channel_z_indices)
        for result_index, image in self.iter_selected_pages(
                image_paths, channel_z_indices, channels, z_slices, acquisition_order, abort_checker):
            output[result_index] = image
        if abort_checker and abort_checker():
            return None
        return output

    def get_c_first_image_location(self, c, z, t):
        c = c + 1
        if (c == self.c):
            c = 0
            z = z + 1
            if (z == self.z):
                z = 0
                t = t + 1
        return c, z, t

    def get_location(self, c, z, t, list_c, list_t, order, func_get_idx):
        if (order == 'ZYX'):
            [img_c, img_z, img_t] = func_get_idx(list_c, z, list_t)
            list_c = img_c
            list_t = img_t
            z = img_z
            c = 0
            t = 0
        elif order == 'ZCYX':
            [img_c, img_z, img_t] = func_get_idx(c, z, list_t)
            list_c = 0
            list_t = img_t
            z = img_z
            c = img_c
            t = 0
        elif order == 'TZCYX':
            [img_c, img_z, img_t] = func_get_idx(c, z, t)
            list_c = 0
            list_t = 0
            c = img_c
            z = img_z
            t = img_t

        return c, z, t, list_c, list_t

    def get_z_first_image_location(self, c, z, t):
        z = z + 1
        if (z == self.z):
            z = 0
            c = c + 1
            if (c == self.c):
                c = 0
                t = t + 1
        return c, z, t

    def get_out_prefix(self, inputPath):
        basename = os.path.basename(inputPath)
        idx = basename.index('_t_')
        prefix = basename[0:idx]
        prefix = prefix + "_imagejStack"
        return prefix

    def get_group_slices(self,imagelist):
        if(len(imagelist)>0):
            with TiffFile(imagelist[0]) as tif:
                self.groupslices = len(tif.pages)
                return self.groupslices
        else:
            return -1

    def save_data(self, img, outpath, folder_name, prefix, curpos=0, curtp=0, curch=0, axes='ZYX'):
        save_path = os.path.join(outpath, folder_name)
        if (os.path.exists(save_path) == False):
            os.mkdir(save_path)
        if (axes == 'ZYX'):
            tiff_file_name = os.path.join(save_path, prefix + '_t_' + str(curtp) + '_p_' + str(curpos) + '_c_' + str(
                curch) + '.tiff')
        else:
            tiff_file_name = os.path.join(save_path, prefix + '_t_' + str(curtp) + '_p_' + str(curpos) + '.tiff')
        tifffile.imwrite(
            tiff_file_name,
            img,
            imagej=True,
            resolution=(1. / self.PixelSize, 1. / self.PixelSize_Y),
            #compression='zlib',
            metadata={
                'unit': 'um',
                'axes': 'TZCYX',
                'spacing': self.step,
            }
        )

    def save_data_with_tags(self, image, input_path, output_folder):
        try:
            base_name = os.path.basename(input_path)
            output_path = os.path.join(output_folder, base_name)
            if base_name in self.tags.keys():
                imagedescription = self.tags[base_name].get('ImageDescription').value
            else:
                imagedescription = self._get_default_image_description()
            extratags = [(274, 'H', 1, 1, False)]#orientation
            tiff_tags = {
                'compression': None,
                'resolution': (1e4 / self.PixelSize, 1e4 / self.PixelSize_Y),
                'resolutionunit': 'CENTIMETER',
                'bitspersample': 16,
                'description': imagedescription,
                'metadata':None,
                'extratags':extratags,
                'rowsperstrip':image.shape[-2]
            }

            if os.path.exists(output_path):
                try:
                    os.remove(output_path)
                except Exception as e:
                    litscan_log.log_error(f"Failed in delete file : {output_path}, error msg: {str(e)}")
            with TiffWriter(output_path) as tif_writer:
                for img in image:
                    tif_writer.write(img, **tiff_tags)
        except:
            litscan_log.log_error(f"save failed: {output_path}, error: {str(e)}")
            return False
        return True

    def get_tif_tags(self,folder_path):
        self.tags.clear()
        file_list = self.get_tiff_file_list(folder_path)
        for file_name in file_list:
            with tifffile.TiffFile(file_name) as tif:
                file_base_name = os.path.basename(file_name)
                if len(tif.pages)>0:
                    self.tags[file_base_name] = tif.pages[0].tags

    def get_max_image_number_in_file(self,image_width, image_height, channel_size, slice_size):
        big_tif_enable = False
        tile_enable = False
        tile_width = DEFAULT_IMAGE_TILE_WIDTH
        tile_height = DEFAULT_IMAGE_TILE_HEIGHT

        image_size = image_width * image_height * 2
        file_limit_size = IMAGE_FILE_LIMIT_4G
        all_chn_img_size_per_slice = image_size * channel_size

        if all_chn_img_size_per_slice > file_limit_size:
            file_limit_size = IMAGE_FILE_LIMIT_16G
            big_tif_enable = True
            tile_enable = True

        total_images = channel_size * slice_size
        max_image_in_file = file_limit_size // image_size

        if self.IS_ACQORDER_CHANNEL_FIRST(self.acquireOrder):
            max_image_in_file = max_image_in_file - max_image_in_file % channel_size

        if max_image_in_file == 0:
            max_image_in_file = channel_size if (self.IS_ACQORDER_CHANNEL_FIRST(self.acquireOrder)) else 1

        file_count = total_images // max_image_in_file
        if total_images % max_image_in_file != 0:
            file_count += 1

        return (big_tif_enable, image_width, image_height, max_image_in_file,
                file_count, tile_enable, tile_width, tile_height)
    def save_split_data(self, data, output_dir, base_name, max_per_file, file_count, num_channels,
                        big_tif_enable, tile_enable, tile_width, tile_height):
        if file_count > 1:
            root, ext = os.path.splitext(base_name)
            if ext.lower() in ('.tif', '.tiff'):
                base_name = root
        for file_idx in range(file_count):
            start_idx = file_idx * max_per_file
            end_idx = min((file_idx + 1) * max_per_file, data.shape[0])

            if start_idx >= end_idx:
                continue
            if(file_count>1):
                file_name = f"{base_name}_g_{file_idx}.tiff"
            else:
                file_name = f"{base_name}"

            file_path = os.path.join(output_dir, file_name)

            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except Exception as e:
                    litscan_log.log_error(f"Failed in delete file : {file_path}, error msg: {str(e)}")

            start_frame = file_idx * max_per_file
            end_frame = min((file_idx + 1) * max_per_file, data.shape[0])

            current_data = data[start_frame:end_frame]

            if not current_data.any():
                litscan_log.log_error(f"file {file_path} has no data")
                continue

            try:
                with TiffWriter(file_path, bigtiff=big_tif_enable) as tif_writer:
                    current_base_name = os.path.basename(file_path)
                    if current_base_name in self.tags:
                        imagedescription = self.tags[current_base_name].get('ImageDescription').value
                    else:
                        imagedescription = self._get_default_image_description()
                    extratags = [(274, 'H', 1, 1, False)]  # orientation topleft
                    tiff_tags = {
                        'compression': None,
                        'resolution': (1e4 / self.PixelSize, 1e4 / self.PixelSize_Y),
                        'resolutionunit': 'CENTIMETER',
                        'bitspersample':16,
                        'description':imagedescription,
                        'metadata': None,
                        'extratags': extratags,
                        'rowsperstrip': data.shape[-2]
                    }

                    if tile_enable:
                        tiff_tags['tile'] = (tile_height, tile_width)

                    for i, img in enumerate(current_data):
                        if (i + 1) % 10 == 0 or i == len(current_data) - 1:
                            litscan_log.log_debug(f"write {file_path}:  {i + 1}/{len(current_data)}")

                        tif_writer.write(img, **tiff_tags)
            except Exception as e:
                litscan_log.log_error(f"save failed: {file_path}, error: {str(e)}")
                return False

        return True
    # def save_data_TZCYX(self,tiff_list_p,outpath, prefix, curpos = 0):
    #     save_path = os.path.join(outpath, "hyperstack_tiff")
    #     if (os.path.exists(save_path) == False):
    #         os.mkdir(save_path)
    #     for p in range(self.p):
    #         tiff_file_name = os.path.join(save_path, prefix + '_t_' + str(curtp) + '_p_' + str(curpos) + '_c_' + str(
    #             curch) + '.tiff')
    #         tiff_c = np.dstack([tiff_list_p[p][t]])

    def get_pos_from_filename(self, filename):
        pi = filename.find("_p_")
        if (pi > 0):
            ei = filename.find("_g_")
            if (ei <= 0):
                ei = filename.find(".tif")
            if (ei > 0):
                pp = int(filename[pi + 3:ei])
                return pp
            else:
                pp = int(filename[pi + 3:])
                return pp
        else:
            return -1
    def get_tp_from_filename(self, filename):
        ti = filename.find("_t_")
        if (ti > 0):
            pi = filename.find("_p_")
            if (pi <= 0):
                pi = filename.find("_g_")
            if (pi <= 0):
                pi = filename.find(".tif")
            if (pi > 0):
                tp = int(filename[ti + 3:pi])
                return tp
        else:
            return 0

    def get_group_from_file(self, filename):
        gi = filename.find("_g_")
        if (gi > 0):
            ei = filename.find(".tif")
            gg = int(filename[gi + 3:ei])
            return gg
        else:
            return 0

    def read_settings(self, path, load_tags=True):
        mda_path = os.path.join(path, 'mda_summary.json')
        with open(mda_path, 'r+') as f:
            str_json = f.read()
        settings = json.loads(str_json)

        acquire_order = settings.get('Acquisition Order')
        if acquire_order is None:
            acquire_order = settings.get('AcquisitionOrder', 0)
            litscan_log.log_info(
                f"Missing 'Acquisition Order' in {mda_path}, fallback to {acquire_order}"
            )

        self.acquireOrder = int(acquire_order)
        self.tp = settings['Number of TimePoints']
        self.p = settings['Number of Positions']
        self.c = settings['Number of Channels']
        self.z = settings['Number of Slices']
        self.y = settings['Height']
        self.x = settings['Width']

        self.PixelSize = float(settings['PixelSize(um)'])
        if 'PixelSize_Y(um)' in settings:
            self.PixelSize_Y = float(settings['PixelSize_Y(um)'])
        else:
            self.PixelSize_Y = self.PixelSize
        self.step = float(settings['Z-Step(um)'])
        if load_tags:
            self.get_tif_tags(path)
        else:
            self.tags.clear()

    def get_voxel_size(self):
        return [self.step, self.PixelSize_Y, self.PixelSize]

    def get_tiff_file_list(self, path):
        if len(path)>0:
            filelist = os.listdir(path)
            self.imagelist.clear()
            for item in filelist:
                if os.path.splitext(item)[1].lower() in {'.tif', '.tiff'}:
                    self.imagelist.append(os.path.join(path, item))
            self.imagelist = natsorted(self.imagelist, alg=ns.PATH)
            imageidx = 0
            for item in self.imagelist:
                # print(imageidx, " ", item)
                imageidx = imageidx + 1
            return self.imagelist
    def get_tiff_file_list_without_spiltno(self,path):
        image_list = self.get_tiff_file_list(path)
        total_file_list = []
        if len(image_list)>0:
            first_file_name = image_list[0]
            pattern = r'_g_\d+\.tiff$'
            split_data_file = bool(re.search(pattern, first_file_name))
            if split_data_file:
                for file_name in image_list:
                    g_index = file_name.find('_g_')
                    total_file_list.append(file_name[:g_index])
                return np.unique(total_file_list).tolist()
            else:
                return image_list

    def load_tiff_file_by_name(self,input_path):
        images = []
        if input_path.endswith('.tiff'):
            with TiffFile(input_path) as tif:
                for page in tif.pages:
                    images.append(page.asarray())
        else:
            base_name = os.path.basename(input_path)
            folder_path = os.path.dirname(input_path)
            tiff_files = self.get_tiff_file_list(folder_path)
            matching_files = []
            for file_path in tiff_files:
                file_name = os.path.basename(file_path)
                if file_name.startswith(base_name) or base_name in file_name:
                    matching_files.append(file_path)

            for file_path in matching_files:
                with TiffFile(file_path) as tif:
                    for page in tif.pages:
                        images.append(page.asarray())

        return np.asarray(images)

    def merge_channel_max(self,data):
        """
        get the MIP between channels
        Parameters
        ----------
        data :the np.array,load from tifffile, is shape of[Z*C,Y,X]

        Returns np.array shape of [Z,Y,X]
        -------
        """
        channelsize = self.c
        if channelsize==1:
            return data
        outdata = np.zeros((self.z,self.y,self.x))
        if self.IS_ACQORDER_CHANNEL_FIRST(self.acquireOrder):
            for i in range(0,data.shape[0],channelsize):
                z_idx = i//channelsize
                channel_data = data[i:i+channelsize]
                outdata[z_idx] = np.max(channel_data,axis=0)

        else:
            split_arrays = np.array_split(data, channelsize, axis=0)
            outdata[:] = np.max(split_arrays,axis=0)
        return outdata


    def get_files_with_same_prefix(self, folder_path, prefix):
        """
        get the file list has same prefix
        """
        tiff_files = self.get_tiff_file_list(folder_path)
        matching_files = []

        for file_path in tiff_files:
            file_name = os.path.basename(file_path)
            # 移除_g_数字.tiff部分来比较前缀
            pattern = r'_g_\d+\.tiff$'
            if re.search(pattern, file_name):
                base_prefix = re.sub(pattern, '', file_name)
            else:
                base_prefix = os.path.splitext(file_name)[0]

            if base_prefix == prefix:
                matching_files.append(file_path)

        return matching_files
    def get_tiff_group_num(self, imagelist, t, p):
        return len(imagelist) / (t * p)

    def get_max_group_slices(self, group_size):
        if (group_size == 1):
            return self.z * self.c
        else:
            return math.floor((4 * 1024 - 16 )* 1024 * 1024 / (self.x * self.y * 2))

    def get_c_idx(self, z, g, channel, slices, group_slices):
        zid = z + g * group_slices
        if (self.IS_ACQORDER_CHANNEL_FIRST(self.acquireOrder)):
            return zid % channel
        else:
            return zid // slices
    def get_data_list(self, order='ZYX'):
        tiff_list_p = [None] * self.p
        list_c_size = self.c
        list_t_size = self.tp
        image_c_size = 1
        image_t_size = 1
        if (order == 'ZCYX'):
            list_c_size = 1
            image_c_size = self.c
        elif (order == 'TZCYX'):
            list_c_size = 1
            list_t_size = 1
            image_t_size = self.tp
            image_c_size = self.c
        tiff_list_c = [None] * list_c_size
        tiff_list_t = [None] * list_t_size
        for pos in range(self.p):
            for tp in range(list_t_size):
                for ch in range(list_c_size):
                    tiff_list_c[ch] = np.empty([image_t_size, self.z, image_c_size, self.y, self.x], np.uint16)
                tiff_list_t[tp] = tiff_list_c.copy()
            tiff_list_p[pos] = tiff_list_t.copy()
        tiff_list_c.clear()
        tiff_list_t.clear()
        return tiff_list_p

    def load_data_in_memory(self, path, axes='ZYX'):
        self.read_settings(path)
        imagelist = self.get_tiff_file_list(path)
        tiff_list_p = self.get_data_list(axes)
        start_time = time.time()
        if (self.IS_ACQORDER_CHANNEL_FIRST(self.acquireOrder)):
            func_get_idx = self.get_c_first_image_location
        else:
            func_get_idx = self.get_z_first_image_location
        for pos in range(self.p):
            z = c = t = 0
            list_c = list_t = 0
            for imagestack in imagelist:
                currpos = self.get_pos_from_filename(imagestack)
                if (currpos != pos):
                    continue
                time_read_start = time.time()
                deltaTimeT = 0
                with TiffFile(imagestack) as tif:
                    deltaTimeT = self.getKeyvalue(tif.pages[0].tags["ImageDescription"].value,"deltatime")
                    for page in tif.pages:
                        image = page.asarray()
                        tiff_list_p[pos][list_t][list_c][t, z, c, :, :] = image
                        # image_tiff[t,z,c,::] = image
                        [c, z, t, list_c, list_t] = self.get_location(c, z, t, list_c, list_t, axes, func_get_idx)
                self.deltaTime.append(deltaTimeT)
        seconds = time.time() - start_time
        m, s = divmod(seconds, 60)
        h, m = divmod(m, 60)
        print("Time cost(s):{:d}h{:d}m{:d}s".format(int(h), int(m), int(s + 1)))
        return tiff_list_p

    def getKeyvalue(self, strInput, key):
        pos = strInput.find(key)
        kvpairstr = strInput[pos:]
        pos_begin = kvpairstr.find("=")
        pos_end = kvpairstr.find("\n")
        if pos_end == -1:
            pos_end = len(kvpairstr)
        valstr = kvpairstr[pos_begin + 1:pos_end]
        value = 0
        if (len(valstr) > 0):
            value = int(valstr)
        return value

if __name__ == '__main__':
    folder_path = r"D:\testdata\unitest\filelist_python_zlib_1\multiview_0"
    tiffloader = litoneTiff(folder_path)
    axes = 'TZCYX'
    tiff_list_p = tiffloader.load_data_in_memory(folder_path, axes)
    for p in range(len(tiff_list_p)):
        for t in range(len(tiff_list_p[p])):
            for c in range(len(tiff_list_p[p][t])):
                tiffloader.save_data(tiff_list_p[p][t][c], folder_path, "hyperstack_tiff", "imagejStack", p, t, c)
