# 2D 亥姆霍兹方程求解器代码分析文档

## 概述

本代码实现了一个基于**有限差分频域（FDFD, Finite Difference Frequency Domain）**方法的2D亥姆霍兹方程求解器。该求解器主要用于模拟波在包含散射体的介质中的传播，适用于声学、电磁学等物理场问题的数值仿真。

## 核心物理方程

代码求解的是**亥姆霍兹方程（Helmholtz Equation）**：

```
∇²u + k²(x)u = f(x)
```

其中：
- `u(x)` 是待求解的波场（复数）
- `k(x) = ω/c(x)` 是空间相关的波数
- `ω` 是角频率
- `c(x)` 是空间相关的波速
- `f(x)` 是源项

## 代码结构分析

### 1. HelmholtzSolver 类

#### 1.1 初始化方法 `__init__`

**功能：** 初始化求解器的基本参数和网格设置

**参数说明：**
- `N=128`: 网格大小，创建 N×N 的均匀网格
- `L=2.0`: 物理域尺寸（米）
- `pml_width=10`: 完美匹配层（PML）的厚度，用于吸收边界条件

**关键步骤：**
1. 计算网格间距：`dx = L / N`
2. 构建离散拉普拉斯算子矩阵（在初始化时完成，避免重复计算）

**代码位置：**
```python
def __init__(self, N=128, L=2.0, pml_width=10):
    self.N = N
    self.L = L
    self.dx = L / N
    self.pml_width = pml_width
    self.shape = (N, N)
    self.Laplacian = self._build_laplacian()
```

---

#### 1.2 拉普拉斯算子构建 `_build_laplacian`

**功能：** 使用五点差分格式（5-point stencil）构建离散拉普拉斯算子

**数学原理：**

在2D笛卡尔坐标系中，拉普拉斯算子为：
```
∇²u = ∂²u/∂x² + ∂²u/∂y²
```

使用中心差分格式离散化：
```
∂²u/∂x² ≈ (u_{i+1,j} - 2u_{i,j} + u_{i-1,j}) / dx²
∂²u/∂y² ≈ (u_{i,j+1} - 2u_{i,j} + u_{i,j-1}) / dx²
```

因此五点差分格式为：
```
∇²u_{i,j} ≈ (u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1} - 4u_{i,j}) / dx²
```

**矩阵结构：**

将2D网格展平为1D向量（按行优先），拉普拉斯算子表示为稀疏矩阵：
- 对角线：`-4/dx²`（中心点）
- 次对角线：`1/dx²`（上下左右邻居）

**代码实现：**
```python
def _build_laplacian(self):
    N = self.N
    dx = self.dx
    
    # 标准 5点差分 stencil
    e = np.ones(N*N)
    # 构造稀疏矩阵: Dxx + Dyy
    diags = [e, e, -4*e, e, e]  # 上、左、中心、右、下
    offsets = [-N, -1, 0, 1, N]  # 对应的偏移量
    L_mat = sp.spdiags(diags, offsets, N*N, N*N)
    
    return L_mat / (dx**2)
```

**矩阵结构示意图：**
```
对于 N=4 的情况，矩阵结构如下（只显示非零元素）：
    0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
0  -4   1   0   0   1   0   0   0   0   0   0   0   0   0   0   0
1   1  -4   1   0   0   1   0   0   0   0   0   0   0   0   0   0
2   0   1  -4   1   0   0   1   0   0   0   0   0   0   0   0   0
...
```

---

#### 1.3 PML 吸收边界条件 `_create_pml_mask`

**功能：** 创建完美匹配层（Perfectly Matched Layer, PML）掩码，用于模拟开放边界条件

**物理原理：**

在有限域中求解开放边界问题，需要避免边界反射。PML通过在边界区域逐渐增加吸收系数（虚部），使波在到达边界前被吸收。

**实现方法：**

1. 在边界区域创建渐变掩码
2. 使用二次函数实现平滑过渡：`val = ((w - i) / w)²`
3. 在四个边界（上、下、左、右）都应用PML

**代码实现：**
```python
def _create_pml_mask(self):
    mask = np.zeros((self.N, self.N))
    w = self.pml_width
    
    for i in range(w):
        val = ((w - i) / w) ** 2  # 二次渐变
        mask[i, :] = np.maximum(mask[i, :], val)         # Top
        mask[-(i+1), :] = np.maximum(mask[-(i+1), :], val) # Bottom
        mask[:, i] = np.maximum(mask[:, i], val)         # Left
        mask[:, -(i+1)] = np.maximum(mask[:, -(i+1)], val) # Right
        
    return mask.flatten()
```

**PML掩码示意图：**
```
对于 N=10, pml_width=3 的情况：
边界值分布（从外到内）：
[1.0, 0.44, 0.11, 0.0, 0.0, 0.0, 0.0, 0.11, 0.44, 1.0]
```

---

#### 1.4 散射体生成 `generate_scatterers`

**功能：** 随机生成圆形散射体（硬障碍物）

**参数说明：**
- `num_circles=3`: 散射体数量
- `min_r=0.05`: 最小半径
- `max_r=0.15`: 最大半径

**实现步骤：**

1. 创建坐标网格：使用 `np.meshgrid` 生成 (x, y) 坐标
2. 随机生成圆形散射体：
   - 随机中心位置：`(cx, cy)` 在 `[0.2L, 0.8L]` 范围内
   - 随机半径：`r` 在 `[min_r, max_r]` 范围内
3. 判断网格点是否在圆内：使用距离公式 `√((x-cx)² + (y-cy)²) < r`

**代码实现：**
```python
def generate_scatterers(self, num_circles=3, min_r=0.05, max_r=0.15):
    grid_x, grid_y = np.meshgrid(np.linspace(0, self.L, self.N), 
                                 np.linspace(0, self.L, self.N))
    
    scatter_mask = np.zeros(self.shape)
    
    for _ in range(num_circles):
        cx = np.random.uniform(0.2*self.L, 0.8*self.L)
        cy = np.random.uniform(0.2*self.L, 0.8*self.L)
        r = np.random.uniform(min_r, max_r)
        
        dist = np.sqrt((grid_x - cx)**2 + (grid_y - cy)**2)
        scatter_mask[dist < r] = 1.0
        
    return scatter_mask
```

**输出：**
- 返回一个 N×N 的掩码数组，其中：
  - `0` 表示空气（背景介质）
  - `1` 表示散射体（硬障碍物）

---

#### 1.5 核心求解方法 `solve`

**功能：** 求解给定频率和几何配置下的波场分布

**参数说明：**
- `omega`: 角频率（rad/s）
- `scatter_mask`: 散射体分布（2D数组）
- `source_type`: 源类型（'point' 或 'plane'）

**求解流程：**

##### 步骤1：定义波数和介质属性

```python
k0 = omega / 1.0  # 假设波速 c = 1
permittivity = np.ones(self.N**2, dtype=np.complex128)
```

- 在散射体区域设置高对比度介质：
  ```python
  permittivity[flat_mask > 0] = 50.0 + 5.0j
  ```
  - 实部 `50.0`：高折射率，模拟硬边界
  - 虚部 `5.0j`：吸收项，模拟能量损失

##### 步骤2：添加PML吸收边界

```python
pml_loss = self._create_pml_mask()
sigma_max = 80.0  # 吸收强度
k_sq_field = (k0**2) * permittivity + 1j * omega * sigma_max * pml_loss
```

- `k_sq_field` 是空间相关的波数平方
- PML项 `1j * omega * sigma_max * pml_loss` 在边界处增加虚部，实现吸收

##### 步骤3：组装线性方程组

将亥姆霍兹方程离散化为：
```
A u = b
```

其中：
- `A = Laplacian + diag(k²(x))`
- `b` 是源项向量

```python
A = self.Laplacian.astype(np.complex128) + sp.diags(k_sq_field)
```

**注意：** 需要将拉普拉斯算子转换为复数类型，以匹配 `k_sq_field` 的复数类型。

##### 步骤4：定义源项

**点源（Point Source）：**
```python
if source_type == 'point':
    src_idx = (self.N//2) * self.N + self.N//4  # 左侧中间位置
    b[src_idx] = 1000.0
```

**平面波源（Plane Wave Source）：**
```python
elif source_type == 'plane':
    col_idx = self.pml_width + 2
    for row in range(self.pml_width, self.N - self.pml_width):
        idx = row * self.N + col_idx
        b[idx] = 100.0
```

##### 步骤5：求解稀疏线性系统

```python
u_flat = spla.spsolve(A, b)
u = u_flat.reshape(self.shape)
```

使用 `scipy.sparse.linalg.spsolve` 直接求解稀疏线性系统。

**输出：**
- 返回 N×N 的复数数组，表示波场的复振幅分布

---

### 2. 主程序流程

#### 2.1 初始化求解器

```python
N = 128
solver = HelmholtzSolver(N=N, L=1.0)
```

#### 2.2 生成随机几何

```python
mask = solver.generate_scatterers(num_circles=4, min_r=0.08, max_r=0.12)
```

#### 2.3 求解不同频率的波场

```python
freq_low = 30.0   # 低频（用于训练）
freq_high = 80.0  # 高频（用于测试/外推）

u_low = solver.solve(omega=freq_low, scatter_mask=mask, source_type='point')
u_high = solver.solve(omega=freq_high, scatter_mask=mask, source_type='point')
```

#### 2.4 可视化结果

创建2×3的子图布局：
- **第一行（低频）：**
  - 几何结构（掩码）
  - 振幅分布 `|u|`
  - 实部分布 `Re(u)`
  
- **第二行（高频）：**
  - 频率信息文本
  - 振幅分布 `|u|`
  - 实部分布 `Re(u)`

---

## 数学细节补充

### 离散化方法

**空间离散化：**
- 使用均匀网格，网格间距 `dx = L/N`
- 五点中心差分格式，精度为 O(dx²)

**频域方法：**
- 直接求解频域方程，无需时间步进
- 适用于单频或窄带问题

### 边界条件处理

1. **PML吸收边界：**
   - 在边界区域添加复数吸收项
   - 实现开放边界条件（无反射）

2. **散射体边界：**
   - 使用高对比度介质参数
   - 模拟硬边界（Dirichlet边界条件）

### 数值方法

**稀疏矩阵求解：**
- 使用 `scipy.sparse` 存储稀疏矩阵
- 使用直接求解器 `spsolve`（适用于2D问题）
- 对于3D或更大规模问题，可能需要迭代求解器

---

## 应用场景

1. **声学仿真：** 模拟声波在复杂介质中的传播
2. **电磁仿真：** 模拟电磁波在非均匀介质中的传播
3. **机器学习数据生成：** 生成不同频率下的波场数据，用于训练神经网络
4. **逆问题研究：** 研究从低频到高频的外推问题

---

## 代码优化建议

1. **矩阵格式转换：**
   - 当前代码可能产生效率警告，建议在求解前将矩阵转换为CSC或CSR格式：
   ```python
   A = A.tocsc()  # 或 A.tocsr()
   ```

2. **内存优化：**
   - 对于大规模问题，可以考虑使用迭代求解器（如GMRES）

3. **并行化：**
   - 生成数据集时可以并行计算不同频率的波场

---

## 总结

本代码实现了一个完整的2D亥姆霍兹方程求解器，具有以下特点：

1. ✅ **完整的物理建模：** 包含PML边界条件和散射体
2. ✅ **高效的数值方法：** 使用稀疏矩阵和直接求解器
3. ✅ **灵活的参数配置：** 支持不同频率、几何和源类型
4. ✅ **可视化功能：** 直观展示波场分布

该代码适用于物理仿真、数值计算和机器学习数据生成等多个应用场景。


