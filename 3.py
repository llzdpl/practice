a= Scalar(1.0,label = "a")
b = Scalar(2.0,label = "b")
c = Scalar(4.0,label = "c")
d = a + b
e = a * c
f = d * e
backward_process = f.backward(draw_graph)
draw_graph(f,"backward")
