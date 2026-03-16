# Generated migration to add label field to Detected
from django.db import migrations, models

class Migration(migrations.Migration):

    dependencies = [
        ('app', '0007_auto_20190904_0957'),
    ]

    operations = [
        migrations.AddField(
            model_name='detected',
            name='label',
            field=models.CharField(max_length=100, null=True, blank=True),
        ),
    ]
