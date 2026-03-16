from django.urls import path

from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('video_stream/', views.video_stream, name='video_stream'),
    path('add_photos/', views.add_photos, name='add_photos'),
    path('add_photos/<slug:emp_id>/', views.click_photos, name='click_photos'),
    path('train_model/', views.train_model, name='train_model'),
    path('detected/', views.detected, name='detected'),
    path('edit_emp/<str:emp_id>/', views.edit_emp, name='edit_emp'),
    path('update_students/', views.update_students, name='update_students'),
    path('analysis/', views.analysis, name='analysis'),
    path('identify/', views.identify, name='identify'),
    path('add_emp/', views.add_emp, name='add_emp'),
    path('daySendMail/', views.daySendMail, name='daySendMail'),
    path('SendMail/', views.SendMail, name='SendMail'),
]