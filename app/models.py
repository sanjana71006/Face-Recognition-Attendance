from django.db import models
from datetime import datetime
import os

# Create your models here.

# sex_choice = (
#     ('Male', 'Male'),
#     ('Female', 'Female')
# )

class Employee(models.Model):
	id = models.CharField(primary_key=True, max_length=10)
	name = models.CharField(max_length=50)
	# contact_number = models.CharField(max_length=50)
	# date_of_birth = models.CharField(max_length=50)
	# date_of_joining = models.CharField(max_length=50)
	# department = models.CharField(max_length=50)
	# designation = models.CharField(max_length=50)
	# gender = models.CharField(max_length=50, choices=sex_choice, default='Male')
	# team = models.CharField(max_length=50)

	def __str__(self):
		return self.name

	def num_photos(self):
		try:
			DIR = f"app/facerec/dataset/{self.name}_{self.id}"
			img_count = len(os.listdir(DIR))
			return img_count
		except:
			return 0 


class Detected(models.Model):
	emp_id = models.ForeignKey(Employee, on_delete=models.CASCADE, null=True)
	time_stamp = models.DateTimeField()
	# session: Morning / Afternoon - used to represent two attendance entries per day
	session = models.CharField(max_length=20, choices=(('Morning','Morning'),('Afternoon','Afternoon')), default='Morning')
	photo = models.ImageField(upload_to='detected/', default='app/facerec/detected/noimg.png')
	# predicted label/name when the detected face isn't linked to an Employee
	label = models.CharField(max_length=100, null=True, blank=True)

	def __str__(self):
		try:
			emp = self.emp_id
			emp_repr = emp.id if emp else (self.label or 'Unknown')
		except:
			emp_repr = 'Unknown'
		return f"{emp_repr} {self.session} {self.time_stamp}"

