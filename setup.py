from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'wamv_py_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),#os.path.join()就是对路径拼接
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),#glob() 是 Python 标准库里用来按通配符（如 *）批量查找文件的函数，会把匹配到的文件路径放进一个列表里返回。
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hlb',
    maintainer_email='hlb@todo.todo',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'los_pid = wamv_py_pkg.los_pid:main',
            'dwa_planner = wamv_py_pkg.dwa_planner:main',
            'grid_mapper = wamv_py_pkg.grid_mapper:main',
            'global_planner = wamv_py_pkg.global_planner:main',
            'map_tf_pub = wamv_py_pkg.map_tf_pub:main',
            'reset_wamv_server = wamv_py_pkg.reset_wamv_server:main',
        ],
    },
)
