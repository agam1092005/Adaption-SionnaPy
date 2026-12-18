from adaption import Adaption

client = Adaption()
for m in client.autoscientist.list_models().models:
    print(m.id, m.model_size, m.methods, m.training_types)