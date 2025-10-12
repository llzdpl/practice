import math


class Scalar:
    def __init__(self, value,prevs=[],op=None,label="",requires_grad=True):
    #op作为操作类型，表示这个标量由什么运算产生 label节点标签 requires_grad=True 需要梯度计算
        self.value = value
    #标量的数值
        self.prevs = prevs
    #前驱节点列表
        self.op = op
        self.label = label
        self.requires_grad = requires_grad


    #节点的全局偏导数
        self.grad = 0.0
    #节点的局部偏导数
        self.grad_wrt = {}
    #作图需要，实际上对计算无作用
        self.back_prop = {}

    def __repr__(self):
        return f"Scalar(value={self.value:.2f},prevs={self.prevs:.2f},label={self.label}),op={self.op}"

    def __add__(self, other):
        if not isinstance(other, Scalar):
            other = Scalar(other,requires_grad = False)
        out = Scalar(self.value + other.value, [self,other],"+")
        out.requires_grad = self.requires_grad or other.requires_grad
        #如果输出有梯度计算那么输入也有梯度计算
        out.grad_wrt = {self: 1, other: 1}
        #定义输出相对于每一个输入的导数
        return out
    def __sub__(self, other):
        if not isinstance(other,Scalar):
            other = Scalar(other,requires_grad = False)
        out = Scalar(self.value - other.value,[self , other],"-")
        #self.value标量对象的实际数字
        out.requires_grad = self.requires_gard or other.requires_grad
        #如果任意一个操作数需要梯度计算，那么其结果都需要梯度计算
        out.grad_wrt = {self:1 , other :-1}
        return out
    def __mul__(self, other):    #标量幂运算
        if not isinstance(other,Scalar):
            other = Scalar(other , requires_grad = False)
        out = Scalar(self.value * other.value,[self,other],"*")
        out.requires_grad = self.requires_grad or other.requires_grad
        out.grad_wrt = {self:other.value,other:self.value}
        return out
    def __pow__(self, other):
        #只考虑对底数的求导，而指数被限制为常数，常数求导为0，且常数无需进行反向传播
        assert isinstance(other(float,int)),"only support int or float"
        #assert 条件（错误信息)  isinstace 检查变量是否是所需类型  isinstance(var, (类型1, 类型2))
        out = Scalar(self.value ** other,[self] , f"**{other}")
        out.requires_grad = self.requires_grad
        out.grad_wrt = {self:other * self.value **(other - 1)}
        return out
    def __rsub__(self,other):
        if not isinstance(other,Scalar):
            other = Scalar(other , requires_grad = False)
            out = Scalar(self.value - other.value,[other,self],"-")
            out.requires_grad = self.requires_grad or other.requires_grad
            out.grad_wrt = {other:1,self:-1}
            return out
    def __radd__(self,other):
        #反射加法定义
        return self.__add__(other)
    def __rmul__(self,other):
        return self.__mul__(other)
    def sigmoid(self):
        s = 1/(1 + math.exp(-self.value))
        out = Scalar(s,[self],"sigmoid")
        out.requires_grad = self.requires_grad
        out.grad_wrt = {self:s * (s - 1)}
        return out

    def backward(self,fn = None):
        #反向传播，计算梯度。以当前节点为顶点的计算图中每个节点的偏导数。fn：画图函数
    #拓扑排序算法，确保每个节点在其所有依赖节点之后被处理。
        def _topo_sort(node):
            def _dfs(node):
                if node not in visited:
                    visited.add(node)
                    for prev in node.prevs:
                        _dfs(prev)
                    order.append(node)

            order,visited = [],set()
            _dfs(node)
            return order


        def _compute_grad_wrt(node, cg_grad):
            node.back_prop = {}
        #存储系欸但的梯度累计（可能来自多次反向传播，批量训练的基础）
            node.grad += cg_grad[node]
            for prev in node.prevs:
                grad_spread = cg_grad[node] * node.grad_wrt[prev]
                cg_grad[prev] = cg_grad.get(prev,0.0) + grad_spread
                node.back_prop[prev] = node.back_prop.get(prev,0.0) + grad_spread

        order = _topo_sort(self)
        re = []
        #保存当前计算图中节点的梯度累计，由于是反向传播算法起，其余节点的梯度初始化为0
        #cg_grad 只跟踪当前这一次反向传播的梯度值
        cg_grad = {self: 1}
        for node in reversed(order):
            _compute_grad_wrt(node, cg_grad)
            if fn:
                re.append(fn(self,"backward"))
        return re



   # 线性回归模型


def mse(errors):
    n = len(errors)
    wrt = {}
    value = 0.0
    requires_grad = False
    for item in errors:
        value += item.value**2 / n
        wrt[item] = 2 * item.value / n
        requires_grad = requires_grad or item.requires_grad
    out = Scalar(value,errors, "mse",requires_grad = requires_grad)
    out.grad_wrt = wrt
    return out


class Linear:

    def __init__(self):
        self.a = Scalar(0.0,label = "b")
        self.b = Scalar(0.0,label = "a")
    #a对应b  b对应a

    def forward(self, x):
        return self.a * x +self.b

    def error(self,x,y):
        return y - self.forward(x)

    def string(self):
        return f"y={self.a.value:.2f}x+{self.b.value:.2f}"

    def parameters(self):
        return [self.a,self.b]

    def __call__(self ,x):
        return self.forward(x)


def draw_graph(root, title="graph"):
    """绘制计算图"""
    print(f"\n{'=' * 50}")
    print(f"计算图: {title}")
    print(f"{'=' * 50}")

    # 收集所有节点
    all_nodes = []
    visited = set()

    def collect_nodes(node):
        if node not in visited:
            visited.add(node)
            for prev in node.prevs:
                collect_nodes(prev)
            all_nodes.append(node)

    collect_nodes(root)

    # 打印节点信息
    print("节点信息:")
    for node in all_nodes:
        print(f"  {node.label}: value={node.value}, grad={node.grad}, op={node.op}")

    # 打印边信息
    print("\n计算关系:")
    for node in all_nodes:
        if node.prevs:  # 如果有前驱节点
            for prev in node.prevs:
                grad_value = node.grad_wrt.get(prev, 0) if hasattr(node, 'grad_wrt') else 0
                print(f"  {prev.label} --[{node.op}(grad={grad_value})]--> {node.label}")

    print(f"{'=' * 50}")

# autograd
a = Scalar(1.0,label= "a")
b = Scalar(2.0,label= "b")
c = a + b
if not isinstance(c,Scalar):
    c = Scalar(float(c),label = "c")

c.backward()
draw_graph(c, "backward")

