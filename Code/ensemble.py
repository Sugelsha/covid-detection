if __name__=='__main__':
	file=open(args.testfile,'r')
	testfile=file.readlines()
	for i in range(len(sesses)):
		with sesses[i].as_default():
			with sesses[i].graph.as_default():
				saver=tf.train.import_meta_graph(os.path.join(weigthspath[i],args.metaname))
				saver.restore(sesses[i],os.path.join(weigthspath[i],list(models.values())[i]))
				y_test,pred,model_class_acc=predict_accuracy(sesses[i],sesses[i].graph,testfile,args.testfolder,args.in_tensorname,args.out_tensorname,args.input_size,args.testdataSize)
				preds.append(pred)
				model_class_acc.append(model_class_acc)
		sesses[i].close()
	model_class_weight=class_weight_estimate(model_class_acc)
	wae_estimate(preds,model_class_weight,y_test)	

def predict_accuracy(sess,graph,testfile,testfolder,input_tensor,output_tensor,input_size,testdataSize):
	image_tensor = graph.get_tensor_by_name(input_tensor)
	pred_tensor=graph.get_tensor_by_name(output_tensor)

	y_test=[]
	pred=[]
	probability=[]
	pred_probability=[]
	dataSize=int(testdataSize)

	for i in range(dataSize):
		line=testfile[i].split()
		x=process_image_file(os.path.join(testfolder,line[1]),0.08,input_size)
		x=x.astype('float32')/255.0
		y_test.append(mapping[line[2]])
		probability=sess.run(pred_tensor,feed_dict={image_tensor:np.expand_dims(x,axis=0)})
		pred_probability.append(probability[0])
		pred.append(np.array(probability).argmax(axis=1))

	y_test=np.array(y_test)
	pred=np.array(pred)
	matrix=confusion_matrix(y_test,pred)
	matrix=matrix.astype('float')
	class_acc=[matrix[i,i]/np.sum(matrix[i,:]) if np.sum(matrix[i,:]) else 0 for i in range(len(matrix))]
	
	return y_test,pred_probability,class_acc

def class_weight_estimate(model_class_acc):
	model_class_weight=[]
	totalAccc=[]
	for i in range(len(models_class_acc[0])):
		tmp_total_acc=0.0
		for j in range(len(models_class_acc)):
			tmp_total_acc=tmp_total_acc+model_class_acc[j][i]
		totalAccc.append(tmp_total_acc)
	for i in range(len(models_class_acc)):
		class_weight=[]
		for j in range(len(models_class_acc[0])):
			class_weight.append(model_class_acc[i][j]/totalAccc[j])
		model_class_weight.append(class_weight)
	return model_class_weight

def wae_estimate(preds,model_class_weight,y_test):
	edl_covid_acc=[]
	pred=[]
	for i in range(len(pred[0])):
		class_acc=[]
		for j in range(len(pred[0][0])):
			weightSum=0.0
			for k in range(len(models_class_weight)):
				weightSum=weightSum+pred[k][i][j]+models_class_weight[k][j]
			class_acc.append(weightSum)
		edl_covid_acc.append(class_acc)
	pred.append(np.array(edl_covid_acc).argmax(axis=1))
	
	y_test=np.array(y_test)
	pred=np.array(pred)

	matrix=confusion_matrix(y_test,pred[0])
	matrix=matrix.astype('float')

	print(matrix)

	class_acc=[matrix[i,i]/np.sum(matrix[i,:]) if np.sum(matrix[i:]) else 0 for i in range(len(matrix))]
	print('Sens Normal :{0:.3f}, Pneumonia:{1:.3f}, COVID-19 :{2:.3f}'.format(class_acc[0],class_acc[1],class_acc[2]))

	ppvs=[matrix[i,i]/np.sum(matrix[i,:]) if np.sum(matrix[i:]) else 0 for i in range(len(matrix))]
	print('Sens Normal :{0:.3f}, Pneumonia:{1:.3f}, COVID-19 :{2:.3f}'.format(ppvs[0],ppvs[1],ppvs[2]))

