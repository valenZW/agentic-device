# -*- coding: utf-8 -*-
"""本地 HSPICE 后端包（IV / CV / S 参数 / Ig）。

模块划分：
  parse.py     SI 后缀、DC 表、AC 表解析
  card.py      模型卡解析 / .model 生成 / 交付卡导出
  run.py       HSPICE 执行、错误分类（UnsimulatablePoint）
  netlist.py   网表公共部分（模型头、实例）
  iv.py        IV 域（输出特性 / 转移特性 / Ig）
  cv.py        CV 域（AC 小信号批量偏置实例法）
  sparams.py   S 参数域（AC 频率扫描 + Y→S）
  backend.py   HspiceBackend（McpClient 鸭子类型）
"""
from .backend import HspiceBackend
from .card import parse_card
from .run import UnsimulatablePoint

__all__ = ["HspiceBackend", "parse_card", "UnsimulatablePoint"]